'use strict';
const assert=require('node:assert/strict');
const {bridgeGap,recoverGaps,searchCenter}=require('../engine/vision/flight-gap');
const {assessContact}=require('../engine/integration/contact-verification');
const {createGapAudit,maskedTest,run}=require('../benchmark/source_vision/flight_gap_audit');

// Known pinhole cameras, asynchronous shutters and an exact free flight.
const cameras=[2,8].map(cx=>({
  C:[cx,-4,3],
  ray:([u,v])=>[(u-600)/1000,1,(400-v)/1000],
  project:([x,y,z])=>[600+1000*(x-cx)/(y+4),400-1000*(z-3)/(y+4)]
}));
const position=t=>[4+3*t,3+11*t,1+3*t-4.905*t*t];
function makePairs(fn=position) {
  return Array.from({length:11},(_,frame)=>{
    const t=frame/50,frameB=Math.round(frame*1.2),dt=frameB/60-t;
    return {frame,t,frameB,dt,readyAt:t+.3,trackA:'A',trackB:'B',batch:0,
      source:'two_source_rays',a:cameras[0].project(fn(t)),b:cameras[1].project(fn(t+dt))};
  });
}
const norm=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]));
const remove=(data,length)=>data.filter(p=>p.frame<4 || p.frame>=4+length);
const pairs=makePairs();
for (const length of [1,2,3]) {
  const visible=remove(pairs,length);
  const before=JSON.stringify(visible);
  const {bridges}=recoverGaps(visible,cameras);
  assert.equal(JSON.stringify(visible),before);
  assert.equal(bridges.length,1);
  const bridge=bridges[0];
  assert.equal(bridge.scoreEligible,false);
  assert.equal(bridge.estimates.length,length);
  for (const sample of bridge.estimates) {
    assert.ok(norm(sample.position,position(sample.t))<1e-7);
    assert.equal(sample.observed,false);
    assert.equal(sample.scoreEligible,false);
    assert.equal(sample.readyAt,visible.at(-1).readyAt);
    assert(!('xyz' in sample || 'observations' in sample || 'source' in sample));
    const truth=pairs[sample.frame];
    const center=searchCenter(bridge,cameras,1,truth.t+truth.dt);
    assert.ok(norm(center.pixel,truth.b)<1e-7);
    assert.equal(center.scoreEligible,false);
    assert.equal(searchCenter(bridge,cameras,1,0),null);
    assert.equal(assessContact(Array(7).fill({t:sample.t,readyAt:sample.readyAt,p:sample})).status,'review');
  }
  assert.equal(maskedTest(pairs,length,cameras).correctedProjection.p90Px,0);
}
// Mask the centre of the run in both cameras. Poisoning its coordinates
// changes the evaluation error, but must not alter admission of the bridge.
const altered=structuredClone(pairs);
altered[5].a[0]+=80;
altered[5].b[0]-=60;
const poison=maskedTest(altered,1,cameras);
assert.equal(poison.estimatedFrames,1);
assert.equal(poison.correctedProjection.medianPx,80);
assert.equal(recoverGaps(remove(pairs,4),cameras).bridges.length,0);
assert.equal(bridgeGap(pairs.slice(0,1),pairs.slice(3),cameras).reason,'support');
assert.throws(()=>recoverGaps(pairs.slice().reverse(),cameras),/unordered/);
for (const change of [
  {frameB:pairs[3].frameB},{t:1},{dt:.018},{trackA:'other'},{trackB:'other'},
  {batch:1},{ambiguous:true},{source:'estimated'},{a:[700,100]},
  {a:[NaN,0]},{readyAt:0}
]) {
  const visible=remove(pairs,2);
  visible[4]={...visible[4],...change};
  assert.equal(recoverGaps(visible,cameras).bridges.length,0);
}
for (const fn of [
  t=>[4,9+10*t,.82-4.905*t*t],
  t=>[4,3+9*t,.09-4.905*(t-.1)**2],
  t=>[4,3+9*t,1+8*Math.abs(t-.1)-4.905*(t-.1)**2]
]) assert.equal(recoverGaps(remove(makePairs(fn),2),cameras).bridges.length,0);
const audit=createGapAudit();
assert.throws(()=>audit.push({frame:2,t:.04}),/contiguous/);
assert.throws(()=>audit.report(1),/incomplete/);
assert.throws(()=>createGapAudit().push({frame:0,t:0,modes:{
  'rate-aware':{source:null,sourceAlternatives:[{}]}}}),/single-hypothesis/);
const empty=createGapAudit();
empty.push({frame:0,t:0,modes:{'rate-aware':{source:null}}});
assert.equal(empty.report(1).estimates,0);

run().then(report=>{
  assert.equal(report.frames,219402);
  assert.equal(report.observedOnly.frames,11827);
  assert.equal(report.observedAndEstimated.frames,report.estimates+11827);
  assert.equal(report.scoreEligible,false);
  assert.ok(report.bridges>200);
  assert.ok(report.sameLocalTracks.observedAndEstimated.framesInRunsAtLeast10>
    report.sameLocalTracks.observedOnly.framesInRunsAtLeast10);
  for (const trial of report.masked) {
    assert.ok(trial.estimatedFrames>0 && trial.estimatedFrames<trial.maskedFrames);
    assert.equal(trial.linearPixels.count,trial.correctedProjection.count);
    assert.ok(trial.correctedProjection.medianPx<trial.linearPixels.medianPx);
  }
  console.log('Flight gap checks passed on synthetic flights and the full PadelVic replay.');
}).catch(e=>{console.error(e);process.exitCode=1;});
