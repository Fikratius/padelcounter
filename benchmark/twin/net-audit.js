'use strict';
// node benchmark/twin/net-audit.js optical.jsonl > audit.json
// Passive diagnostics for an observation-only optical replay. Never send
// reconstructed positions, annotations or external decisions to the judge.
const {createInterface} = require('node:readline');
const {createReadStream} = require('node:fs');
const {createHash} = require('node:crypto');
const assert = require('node:assert/strict');
const {createRallySegmentation} = require('../../engine/integration/rally-segmentation');
const {createOpticalSession} = require('../../engine/integration/optical-session');
const {createAutomaticScoreFlow} = require('../../engine/integration/automatic-score-flow');
const {createLiveServeCues} = require('../../engine/integration/live-serve-cues');
const {route} = require('../../engine/integration/recovery-lane');
const {solve} = require('../../engine/vision/glass-ray-fit');
const {ray,uniqueStereo} = require('../../engine/vision/ray-flight');
const {createObserver} = require('../../engine/vision/rig-game');
const {serveWindows} = require('../../engine/vision/serve-windows');

// Upper bound on distance from the net under tracker's existing .35 m
// uncertainty and .12 m ray-gap gates. For closest-approach depths a,b
// and ray angle theta, max(a,b)*sin(theta) <= camera separation B. Thus
// sigma >= min(a,b)^2 * hypot(angularSigmas) / B. The pair midpoint may
// add at most half the gap to the nearer ray endpoint. This concerns only
// the direct serve branch, never the coarse-depth serve-window detector.
function depthBound(rs) {
  const [a,b] = rs;
  const separation = Math.hypot(...a.origin.map((x,i)=>x-b.origin[i]));
  const offset = Math.max(Math.abs(a.origin[0]), Math.abs(b.origin[0]));
  return offset+.06+Math.sqrt(.35*separation/Math.hypot(a.angularSigma,b.angularSigma));
}

// Count individual samples with a server at the back, forward partner
// and two deep opponents. These are not complete multi-frame formations.
function setup(players) {
  if (players.length!==4 || !players.every(p=>p.observed)) return false;
  const own = side => players.filter(p=>p.side===side).map(p=>Math.abs(p.xy[1]-10));
  return [-1,1].some(s=>own(s).length===2 && Math.max(...own(s))>=6.8 &&
                         Math.min(...own(s))<5.8 && Math.min(...own(-s))>=5.7);
}

// Diagnostic, never a replacement for an observation. Fit a ballistic
// path on four original stereo pairs to either side of a withheld pair.
// Test transverse residuals on both withheld rays. This can detect
// inconsistency, but it cannot independently validate recovered depth.
function depthProbe() {
  const rows = [];
  const counts = {windows:0,late:0,plausible:0,precise:0,consistent:0,
    withoutSinglePairFix:0,maxDepthM:0,deep:0,lowInward:0,scoreEligible:false};
  function residual(p,r) {
    const d = p.map((x,i)=>x-r.origin[i]);
    const z = d.reduce((a,x,i)=>a+x*r.direction[i],0);
    if (z<=.045) return Infinity;
    return Math.hypot(...d.map((x,i)=>x-z*r.direction[i]))/Math.max(.003,z*r.angularSigma);
  }
  function push(t,readyAt,rs) {
    if (rs.length!==2 || rs[0].camera===rs[1].camera || rs[0].side!==rs[1].side) {
      rows.length = 0;
      return;
    }
    const side = rs[0].side;
    if (rows.length && rows.at(-1).side!==side) rows.length = 0;
    rows.push({t,side,rs,rays:rs.map(ray)});
    if (rows.length>9) rows.shift();
    if (rows.length<9 || t-rows[0].t<.06-1e-8 || t-rows[0].t>.24+1e-8) return;
    counts.windows++;
    const mid = rows[4];
    if (readyAt-mid.t>.5+1e-8) { counts.late++; return; }
    const samples = rows.flatMap((row,i)=>i===4 ? [] : row.rays.map(r=>({t:row.t,r,arc:0})));
    const fit = solve(samples,mid.t,null,false);
    if (!fit || fit.chi>2.5 || fit.peak>4 ||
        !fit.points.every(([x,y,z])=>x>=0 && x<=10 && y>=0 && y<=20 &&
                          z>=.0325 && z<=7 && Math.sign(y-10)===side)) return;
    const speed = Math.hypot(...fit.velocity[0]);
    if (speed<4 || speed>35) return;
    counts.plausible++;
    if (fit.sigma>.35) return;
    counts.precise++;
    if (mid.rays.some(r=>residual(fit.position,r)>2.5)) return;
    counts.consistent++;
    if (!uniqueStereo(mid.rs)) counts.withoutSinglePairFix++;
    const depth = Math.abs(fit.position[1]-10);
    counts.maxDepthM = Math.max(counts.maxDepthM,+depth.toFixed(3));
    if (depth<6.65) return;
    counts.deep++;
    if (fit.position[2]<=1.35 && -side*fit.velocity[0][1]>=4) counts.lowInward++;
  }
  return {push,counts};
}

// Counterfactual only. Cache the original timestamped sample, never
// interpolate, replace, or retime it. updatePlayers ignores duplicate
// timestamps when counting distinct observations for quiet formation.
const MAX_AGE = .24;
function observedContext() {
  let cached = null;
  return (p,t,readyAt)=>{
    if (p) {
      cached = p.players.length===4 && p.players.every(q=>q.observed===true) &&
               p.players.filter(q=>q.side===-1).length===2 &&
               p.t<=t && p.readyAt>=p.t && p.readyAt<=readyAt ? p : null;
    }
    if (cached && (t-cached.t>MAX_AGE+1e-8 || cached.t>t || cached.readyAt>readyAt)) cached = null;
    return p??cached;
  };
}

function runSegment(seg,flow,frame) {
  const boundaries = seg.push(frame);
  const auto = flow.push(frame,boundaries);
  if (auto && auto.kind!=='review') {
    const link = seg.acceptOutcome(auto);
    if (link) boundaries.push(link);
  }
  return {auto,boundaries};
}

function createAudit(header) {
  const session = createOpticalSession(header);
  // The public snapshot omits fit reasons. Replay the same estimators as
  // passive observers and verify their outputs against the real session.
  const flow = createAutomaticScoreFlow({doubleBounceScore:true});
  const base = createRallySegmentation({checkDepartureUncertainty:true});
  const hold = createRallySegmentation({checkDepartureUncertainty:true});
  const holdFlow = createAutomaticScoreFlow({doubleBounceScore:true});
  const probe = depthProbe();
  const context = observedContext();
  let heldTicks = 0, maxSelectedDepthM = 0;
  const serve = createLiveServeCues({rig:{mountSide:header.mountSide}});
  const ingest = createObserver({mountSide:header.mountSide,start:header.start,end:Infinity},{rolling:true});
  const cursor = {};
  const frames = {empty:0,mono:0,competing:0,pairs:0,lateRays:0};
  const pairs = {rejected:{},accepted:0,deep:0,maxDepthM:0,upperBoundM:null};
  const people = {samples:0,complete:0,consecutiveComplete:0,deepSetupSamples:0};
  const windows = {observations:0,skipped:0,geometryRejected:0,missingDepth:0,
    invalidDepth:0,deepFirstAttempt:0,shortCandidates:0,fitRejected:0,
    formationRejected:0,retryRejected:0,accepted:0};
  const timeline = [];
  const ticks = {downwardWindows:0,withFourPairs:0};
  let recent = [], prevComplete = false;
  function push(f) {
    // The real firewall, clock, tracker, segmentation, judge and ledger.
    const u = session.push(f);
    const tr = u.ballTrack;
    if (!tr) return;
    const available = f.candidates.filter(r=>r.readyAt-f.t<=.5+1e-8 && f.readyAt-f.t<=.5+1e-8);
    probe.push(f.t,f.readyAt,available);
    frames.lateRays += f.candidates.length-available.length;
    const selected = tr.status==='hypothesis' ?
      {...tr,observed:!tr.predicted&&tr.observationIds.length>0} : null;
    if (selected?.observed && selected.sigma<=.35 && selected.observationIds.length===2) {
      maxSelectedDepthM = Math.max(maxSelectedDepthM,Math.abs(selected.xyz[1]-10));
    }
    const rs = route({candidates:available},selected).rays;
    const evidence = {...f,players:f.players?.t>=header.start?f.players:null,
      candidates:rs,flightBridge:tr.bridge};
    const s = serve.push(evidence);
    assert.deepEqual(s,u.serveCue);
    const frame = {...evidence,selected,handoff:tr.handoff,occlusion:tr.occlusion,
      serveCue:s,racketCue:u.racketCue,swingCues:u.swingCues,endingCue:u.endingCue,
      bounceCue:u.bounceCue,recoveryCue:tr.continuation};
    const {auto:a,boundaries} = runSegment(base,flow,frame);
    assert.deepEqual(boundaries,u.boundaries);
    assert.deepEqual(a,u.autoEstimate);
    const players = context(frame.players,f.t,f.readyAt);
    if (!frame.players && players) heldTicks++;
    runSegment(hold,holdFlow,{...frame,players});
    const feet = evidence.players?.players;
    const complete = feet?.length===4 && feet.filter(p=>p.side===-1).length===2;
    people.samples += +(!!feet);
    people.complete += +complete;
    people.consecutiveComplete += +(prevComplete && complete);
    people.deepSetupSamples += +(complete && setup(feet));
    prevComplete = complete;

    // As in live-serve-cues, replay the fallback with its rolling cursor.
    // fitRejected and formationRejected are per tested path suffix, not
    // per frame or proposed serve, and can exceed the observation count.
    // On a trim, count only the newest observation, not the recounted prefix.
    const normalized = rs.map(r=>{
      const n = Math.hypot(...r.direction);
      return {...r,direction:r.direction.map(d=>d/n)};
    });
    const {ball,poses} = ingest([{...evidence,candidates:normalized}]);
    if (ball.length && ball.at(-1).t===f.t) {
      if (cursor.first!==ball[0] || cursor.firstPose!==poses[0] ||
          poses[cursor.poseCount]?.t<=cursor.lastTime) {
        cursor.ball = null;
        cursor.first = ball[0];
        cursor.firstPose = poses[0];
        if (ball.length>1) {
          const newest = ball.pop();
          serveWindows(ball,poses,null,cursor);
          ball.push(newest);
        } else cursor.serveDiagnostics = {};
      }
      const previous = cursor.serveDiagnostics ?? {};
      const counts = {};
      serveWindows(ball,poses,null,cursor,counts);
      for (const k in windows) windows[k] += counts[k]-(previous[k]??0);
    }

    if (!rs.length) frames.empty++;
    else if (rs.length===1) frames.mono++;
    else if (rs.length===2 && rs[0].side===rs[1].side && rs[0].camera!==rs[1].camera) {
      frames.pairs++;
      pairs.upperBoundM = Math.max(pairs.upperBoundM??0,depthBound(rs));
      let reason = 'side_or_bounds';
      const st = uniqueStereo(rs,{onReject:r=>{reason=r;}});
      if (st) {
        const d = Math.abs(st.xyz[1]-10);
        pairs.accepted++;
        pairs.maxDepthM = Math.max(pairs.maxDepthM,d);
        if (d>=6.65) pairs.deep++;
      } else pairs.rejected[reason] = (pairs.rejected[reason]??0)+1;
    } else frames.competing++;

    // Opportunity counts only. Actual valley detection and floor fit are
    // counted separately by createMeasuredFloor inside the optical session.
    if (rs.length>2 || new Set(rs.map(r=>r.side)).size>1 ||
        new Set(rs.map(r=>r.camera)).size!==rs.length) {
      recent=[];
    } else if (rs.length) {
      if (recent.length && (recent.at(-1).side!==rs[0].side || f.t-recent.at(-1).t>.12+1e-8)) recent=[];
      recent.push({t:f.t,side:rs[0].side,down:rs.every(r=>r.direction[2]<0),pair:rs.length===2});
      recent=recent.filter(p=>f.t-p.t<=.22+1e-8);
      if (recent.length>=9 && recent.every(p=>p.down)) {
        ticks.downwardWindows++;
        if (recent.filter(p=>p.pair).length>=4) ticks.withFourPairs++;
      }
    }
    for (const e of u.boundaries) {
      if (['serve_attempt_candidate','rally_start_candidate','exchange_candidate','tracking_gap',
           'rally_end_candidate','net_crossing_candidate'].includes(e.kind)) {
        timeline.push({t:e.t,readyAt:e.readyAt,kind:e.kind,attemptId:e.attemptId,reason:e.reason});
      }
    }
    if (a) timeline.push({t:a.t,readyAt:a.readyAt,kind:a.kind??'estimate',
                          attemptId:a.attemptId,reason:a.reason});
  }
  function finish() {
    const result = session.finish();
    const report = flow.report();
    assert.deepEqual(report.counts,result.tracking.flow);
    assert.equal(result.tracking.recovery.usableFrames,frames.mono+frames.pairs);
    pairs.maxDepthM = +pairs.maxDepthM.toFixed(3);
    if (pairs.upperBoundM!==null) pairs.upperBoundM = Math.ceil(pairs.upperBoundM*1000)/1000;
    return {matchId:result.matchId,first:result.first,last:result.last,frames:result.frames,
      measured:frames,uniqueStereo:pairs,players:people,serveCues:serve.report().counts,
      serveWindows:windows,selected:result.tracking.selected,monoSelected:result.tracking.monoSelected,
      depthProbe:probe.counts,
      maxSelectedDepthM:+maxSelectedDepthM.toFixed(3),
      segmentation:result.tracking.segmentation,
      feetShadow:{maxAge:MAX_AGE,heldTicks,segmentation:hold.report().counts,
        flow:holdFlow.report().counts,scoreEligible:false},
      measuredFloor:{...ticks,...result.fit},flow:report.counts,fitDiagnostics:report.diagnostics,
      timeline,estimates:result.points.length,reviews:result.reviews.length,scoreEligible:false};
  }
  return {push,finish};
}

async function audit(file) {
  const hash = createHash('sha256');
  const input = createReadStream(file);
  input.on('data',bytes=>hash.update(bytes));
  let observer;
  for await (const line of createInterface({input,crlfDelay:Infinity})) {
    if (!line.trim()) continue;
    const value = JSON.parse(line);
    if (observer) observer.push(value);
    else observer = createAudit(value);
  }
  if (!observer) throw Error('Empty optical recording');
  return {sha256:hash.digest('hex'), ...observer.finish()};
}
module.exports = {createAudit,audit,depthBound,observedContext,depthProbe};
if (require.main===module) audit(process.argv[2]).then(v=>console.log(JSON.stringify(v,null,2)))
  .catch(e=>{console.error(e);process.exitCode=1;});
