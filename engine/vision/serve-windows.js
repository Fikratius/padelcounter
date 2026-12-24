'use strict';
// Candidate service windows from observed stereo departures. Neither the
// contact, the diagonal bounce nor a fault is certified by this detector.
const median = xs => xs.slice().sort((a,b) => a-b)[Math.floor(xs.length/2)];
const mean = xs => xs.reduce((sum,x) => sum+x,0)/xs.length;
const round = x => Math.round(x*1000)/1000;
const lateralX = p => p.d*Math.tan(p.h);
const flank = attempt => Math.sign(attempt.projectedX ?? attempt.serverX);
const MAX_RETRY_SECONDS = 14, HISTORY_SECONDS = .65;

function line(times, values) {
  const t = mean(times), value = mean(values);
  const slope = mean(times.map((s,i) => (s-t)*(values[i]-value))) /
    mean(times.map(s => (s-t)**2));
  const at = s => value + slope*(s-t);
  const error = times.map((s,i) => Math.abs(at(s)-values[i]));
  return {slope,at,peak:Math.max(...error),mad:median(error)};
}

function departure(path) {
  const first = path[0], last = path.at(-1);
  if (path.length<5 || last.t-first.t<.099 ||
      path.some((p,i) => i && p.t-path[i-1].t>.18)) return null;
  const times = path.map(p => p.t-first.t);
  const depth = line(times,path.map(p => p.d));
  const lateral = line(times,path.map(lateralX));
  const speed = -depth.slope;
  // A noisy endpoint can understate travel. Only a densely observed,
  // consistent stereo track can establish the same span by regression.
  if (first.d-last.d<2.4 && (path.length<8 || speed*times.at(-1)<2.4 ||
      depth.peak>.3 || lateral.peak>.15)) return null;
  if (!(speed>=6 && speed<=35 && depth.mad<=.3 && depth.peak<=.9 &&
        lateral.mad<=.22 && lateral.peak<=.65)) return null;
  // Recover the serving flank from a short backward projection if the
  // beginning of the flight was hidden. Keep only the actual rays as proof.
  const atDepth = d => (depth.at(0)-d)/speed;
  const x = lateral.at(atDepth(8));
  const target = lateral.at(atDepth(-5));
  // A wide first attempt can still be followed by a second serve. Require
  // the projected crossing to be on court, not a legal predicted landing.
  if (atDepth(8)<-.35 || Math.abs(x)>5.3 || Math.abs(x)<.3 ||
      Math.sign(x)*target>.65 || Math.abs(lateral.at(atDepth(0)))>5) return null;
  return {speed, x, target};
}

function formation(poses, start, end, side, fit) {
  // The server can be clipped at the rear edge until just before departure.
  // Check the partner and receivers over a longer interval, and require
  // independent observations of the server around the flight.
  const rows = [], earlier = [];
  let total = 0;
  for (const pose of poses) {
    if (pose.t<start-2.6) continue;
    if (pose.t>end) break;
    const recent = pose.t>=start-1.6;
    if (recent) total++;
    const own = pose.feet.filter(f => f.side===side);
    const other = pose.feet.filter(f => f.side===-side);
    const partner = own.filter(f => f.d<5.8);
    if (partner.length!==1 || !other.length || other.length>2 || other.some(f => f.d<5.7)) continue;
    const server = own.find(f => f.d>=6.8);
    if (recent) rows.push({partner:partner[0].x,other,server:pose.t>=start-1 && server});
    else if (server && other.length===2) earlier.push({server,other});
  }
  const complete = rows.filter(r=>r.other.length===2);
  const partial = complete.length<Math.max(3,total*.5);
  // A receiver can disappear at the rear edge. Require both receivers in
  // an earlier full setup, then keep seeing the targeted receiver in place.
  if (partial) {
    if (fit.method || earlier.length<2 || rows.length<total*.8 ||
        fit.x*fit.target>=0 || Math.abs(fit.target)<1) return null;
    const holdsPosition = f => f.x*fit.target>0 && rows.every(q=>
      q.other.some(p=>Math.abs(p.x-f.x)<1 && Math.abs(p.d-f.d)<1.5));
    if (earlier.slice(-2).some(r=>Math.abs(r.server.x-fit.x)>1.5 ||
        !r.other.some(holdsPosition))) return null;
  }
  const setup = partial ? rows : complete;
  const front = setup.map(r=>r.partner);
  const servers = setup.filter(r=>r.server).map(r=>r.server);
  if (front.length<3 || servers.length<2) return null;
  const positions = servers.map(f=>f.x);
  const serverX = median(positions), partnerX = median(front);
  const centre = Math.abs(serverX)<.35;
  const strict = centre || partial || !!fit.method;
  if (strict && (positions.length<3 || front.length<total*.7)) return null;
  if (median(positions.map(v => Math.abs(v-serverX)))>(strict ? .25 : .6) ||
      median(front.map(v => Math.abs(v-partnerX)))>(strict ? .35 : .65)) return null;
  if (fit.x==null) {
    // A very short near-net track has no reliable back projection. Insist
    // on an unambiguous serving flank and a server advancing from the back.
    if (centre || serverX*fit.target>=0 || servers[0].d-servers.at(-1).d<.5) return null;
  } else {
    if (fit.x*serverX<0 || Math.abs(fit.x-serverX)>(strict ? 1.6 : 2.1)) return null;
    // Feet near the centre line are a weak cue. The flight must supply
    // an independent, clearly diagonal direction.
    if (centre && (fit.target*fit.x>=0 || Math.abs(fit.target)<.8)) return null;
  }
  return {serverX:round(serverX),formationFrames:front.length,serverFrames:positions.length,
    ...(partial?{partialFormation:true}:{})};
}

// A near-net fragment after a short gap is evidence of motion only. Never
// fit a line through the gap: the distant detections can be another object.
function shortDeparture(ball,i) {
  if (i<4 || ball[i].d!=null) return null;
  let j=i;
  while (j>0 && ball[i].t-ball[j-1].t<=.12 && ball[j].t-ball[j-1].t<=.045) j--;
  if (!j || i-j<3) return null;
  const path=ball.slice(j,i+1), a=path[0], last=path.at(-1);
  // One camera may drop out just before the gap. Verify that every
  // intervening bearing remains on the same distant stereo track.
  let k=j-1;
  while (k>0 && ball[k].d==null && ball[k].ids.length===1 && ball[j-1].t-ball[k-1].t<=.06) k--;
  const prior=ball[k];
  if (a.t-ball[j-1].t<=.18 || ball.slice(k+1,j).some(q=>q.side!==prior.side ||
      Math.hypot(q.h-prior.h,q.v-prior.v)>.03)) return null;
  const stereo=path.filter(p=>p.d>0);
  if (!(stereo.length>=2 && a.d>0 && a.d<=4.5 && prior.side===a.side &&
        prior.d>=6.8 && prior.d<11 && a.t-prior.t>.18 && a.t-prior.t<=.35 &&
        last.t-a.t>=.05 && stereo.every(p=>p.z>.7 && p.z<2))) return null;
  const speed=-line(stereo.map(p=>p.t-a.t),stereo.map(p=>p.d)).slope;
  if (speed<6 || speed>35 || Math.abs(last.h)-Math.abs(a.h)<.12 ||
      path.some((p,j)=>p.side!==a.side || !(p.h*a.h>0) ||
        j && (Math.abs(p.h)<=Math.abs(path[j-1].h) ||
          Math.abs(p.h-path[j-1].h)>.25 || Math.abs(p.v-path[j-1].v)>.08))) return null;
  return {path,fit:{speed,x:null,target:lateralX(stereo.at(-1)),method:'short_stereo_departure',
    gapSeconds:round(a.t-prior.t)}};
}

function retryPossible(previous,side,start,ball) {
  if (previous.side!==side || start-previous.start>MAX_RETRY_SECONDS) return false;
  const between = ball.filter(q=>q.t>previous.observedUntil+.8 && q.t<start-.7);
  if (between.some(q=>q.side===side && q.d>0 && q.d<4)) return false;
  const other = between.filter(q=>q.side!==side);
  if (other.length<2) return true;
  // A brief, almost stationary monocular highlight is not a return.
  const a=other[0];
  return other.at(-1).t-a.t<=.12 && other.every(q=>q.ids.length===1 &&
    q.d==null && Math.hypot(q.h-a.h,q.v-a.v)<.025);
}

// A rising diagonal flight must follow a low preparation beside the server.
// Only a retry can be considered while the entire flight remains deep.
function risingDeparture(path,previous) {
  const p=path.at(-1);
  if (!p) return null;
  const partial=p.d>4.5;
  const box=partial?flank(previous):-Math.sign(p.h);
  if (!(p.z>1 && p.h*box<0)) return null;
  const low=path.filter(q=>q.d>=6.8 && q.z!=null && Math.abs(q.z)<.2 && lateralX(q)*box>0);
  if (low.length<3) return null;
  const lift=path.filter(q=>q.t>low.at(-1).t && q.z>.35);
  const a=lift[0];
  if (lift.length<8 || p.t-a.t<.25 || a.t-low.at(-1).t>.2 || a.z>1.3 ||
      p.z-a.z<1 || a.h*p.h>=0 || Math.abs(lateralX(p)-lateralX(a))<1 ||
      lift.some((q,i)=>i && (q.t-lift[i-1].t>.080001 || (q.h-lift[i-1].h)*box>0))) return null;
  const times=lift.map(q=>q.t-a.t);
  const depth=line(times,lift.map(q=>q.d)), lateral=line(times,lift.map(lateralX));
  const speed=-depth.slope;
  if (lateral.peak>.25) return null;
  const prepX=median(low.map(lateralX));
  const preparationRayIds=low.flatMap(q=>q.ids);
  if (partial && a.d-p.d>=1 && speed>=3 && speed<6 && depth.peak<=.65) {
    const x=lateral.at((depth.at(0)-7)/speed);
    if (Math.abs(x-prepX)>.6) return null;
    return {path:lift,fit:{speed,x,target:lateralX(p),method:'partial_retry',preparationRayIds}};
  }

  // At long range disparity is noisy. For a sustained rising diagonal,
  // test a conservative service-line origin at the last low observation.
  // Require independent closing motion, agreement in x and height, and
  // allow at most one isolated bad depth. Never invent a ray at the line.
  const origin=low.at(-1).t, x=lateral.at(origin-a.t);
  if (lift.length<12 || p.t-a.t<.30 || speed<(partial?1.5:3) || x*box<=0 || Math.abs(x-prepX)>.3 ||
      lift.some((q,i)=>i && !(q.v>lift[i-1].v))) return null;
  const closing=lift.reduce((s,q)=>s+(7-q.d)*(q.t-origin),0) /
    lift.reduce((s,q)=>s+(q.t-origin)**2,0);
  const residual=q=>Math.abs(7-closing*(q.t-origin)-q.d);
  const support=lift.filter(q=>residual(q)<=.65);
  if (support.length<lift.length-1 || support[0]!==a || support.at(-1)!==p ||
      median(lift.map(residual))>.4 || Math.max(...lift.map(residual))>1.2 ||
      support.some((q,i)=>i && q.t-support[i-1].t>.080001) ||
      median(low.map(q=>q.d))-p.d<(partial?1:2.4) ||
      closing*(p.t-a.t)<(partial?1:2.4) || (partial?closing<3 || closing>=6:closing<6 || closing>35)) return null;
  return {path:support,fit:{speed:closing,x,target:lateralX(p),preparationRayIds,
    method:partial?'partial_retry':'rising_stereo_departure'}};
}

function serveWindows(ball, poses, trace=null, cursor=null, diagnostics=null) {
  // The replay appends rays in capture order. A delayed pose can affect
  // an older formation, in which case scan again from the beginning.
  const resume=cursor?.ball===ball && cursor.poses===poses &&
    !(poses[cursor.poseCount]?.t<=cursor.lastTime);
  const counts=resume&&cursor.serveDiagnostics?{...cursor.serveDiagnostics}:{observations:0,skipped:0,geometryRejected:0,missingDepth:0,deepFirstAttempt:0,invalidDepth:0,shortCandidates:0,fitRejected:0,formationRejected:0,retryRejected:0,accepted:0};
  const starts = resume?cursor.starts.slice():[];
  let skipUntil = resume?cursor.skipUntil:-Infinity;
  for (let i=resume?cursor.count:0; i<ball.length; i++) {
    const p = ball[i];
    counts.observations++;
    if (p.t<skipUntil) {counts.skipped++;continue;}
    const previous=starts.at(-1);
    const side=p.side;
    const short=shortDeparture(ball,i);
    const couldRetry=previous?.side===side && previous.attempts.length===1 &&
      p.t-previous.start<=MAX_RETRY_SECONDS+HISTORY_SECONDS;
    if (!short && !(p.d>0 && p.d<11 && (p.d<=4.5 || couldRetry))) {counts.geometryRejected++;if(p.d==null)counts.missingDepth++;else if(!(p.d>0&&p.d<11))counts.invalidDepth++;else counts.deepFirstAttempt++;continue;}
    if(short)counts.shortCandidates++;
    const path = [];
    for (let j=i; j>=0 && p.t-ball[j].t<=HISTORY_SECONDS; j--) {
      const q = ball[j];
      if (q.side!==p.side) break;
      if (q.d>0 && q.d<11 && Number.isFinite(q.h)) path.unshift(q);
    }
    function accept(path,fit) {
      const start = path[0].t;
      const players = formation(poses,start,p.t,side,fit);
      const retry=players && previous && flank(previous)*(fit.x ?? players.serverX)>0 &&
        retryPossible(previous,side,start,ball);
      if (fit.method==='partial_retry' && !retry) {counts.retryRejected++;return false;}
      const projectedX=fit.x==null?null:round(fit.x);
      if (trace) trace.push({start,side,end:p.t,stage:players?'accepted':'formation',
        speed:round(fit.speed),originX:projectedX,targetX:round(fit.target),
        ...(fit.method?{method:fit.method}:{})});
      if (!players) {counts.formationRejected++;return false;}
      const attempt = {start,side,...players,rayIds:path.flatMap(q=>q.ids),
        observedUntil:p.t,closingSpeed:round(fit.speed),projectedX,
        ...(fit.method?{method:fit.method}:{}),
        ...(fit.gapSeconds?{gapSeconds:fit.gapSeconds}:{}),
        ...(fit.preparationRayIds?{preparationRayIds:fit.preparationRayIds}:{})};
      // Repeated service from the same box after a short reset is one
      // proposed rally. Do not merge if an intervening return was tracked.
      const attempts = retry ? starts.pop().attempts : [];
      starts.push({...attempt,attempts:[...attempts,attempt]});
      counts.accepted++;
      skipUntil = p.t+1;
      return true;
    }
    if (short || p.d>4.5) {
      const candidate=short ?? risingDeparture(path,previous);
      if (candidate) accept(candidate.path,candidate.fit);else counts.fitRejected++;
      continue;
    }
    // Test suffixes in case a preparation bounce or a stray detection
    // precedes a clean outgoing track. Lock once detected for prefix replay.
    const full=path.slice();
    while (path.length>=5) {
      const fit = departure(path);
      if (fit && accept(path,fit)) break;
      if(!fit)counts.fitRejected++;
      path.shift();
    }
    if (path.length<5 && full.length>=12) {
      const candidate=risingDeparture(full,previous);
      if (candidate) accept(candidate.path,candidate.fit);else counts.fitRejected++;
    }
  }
  if(cursor)Object.assign(cursor,{ball,poses,count:ball.length,poseCount:poses.length,
    lastTime:ball.at(-1)?.t,starts,skipUntil,serveDiagnostics:counts});
  if(diagnostics)Object.assign(diagnostics,counts);
  return starts;
}

module.exports = {serveWindows};
