'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {frames,pixels}=require('../engine/vision/optical-fixture');
const {camerasForMount}=require('../engine/vision/observability');
const {createOpticalSession}=require('../engine/integration/optical-session');
const {createRecoveryLane}=require('../engine/integration/recovery-lane');
const {synthetic}=require('../benchmark/twin/compare-tracking');

test('offline loss injection changes only the estimate, never the official channel',()=>{
 const {before,after}=synthetic({limit:2});
 assert.equal(before.correct,0);
 assert.equal(after.correct,2);
 assert.equal(after.unmatched,0);
 assert.equal(after.bridgedEstimates,2);
 assert.equal(after.verified,0);
});
function replay(edit){
 const stream=createOpticalSession({schema:'swoosh-rays-v1',matchId:'loss',clockId:'simulation',
   fps:50,mountSide:1,firstServerSide:-1,start:0});
 let end;
 const log=[],seen=new Set();
 for(const f of frames({seed:77,limit:1,quantum:.125},p=>end=p.t)){
  const dt=f.t-end;
  edit(f,dt);
  for(const r of f.candidates)seen.add(r.observationId);
  const x=stream.push(f);
  const track=x.ballTrack;
  if(track.predicted)assert.equal(track.observationIds.length,0);
  if(track.bridge){
   const b=track.bridge;
   assert.equal(b.trackId,track.trackId);
   assert.equal(b.readyAt,f.readyAt);
   assert.equal(b.observationIds.length,16);
   assert.ok(b.observationIds.every(id=>seen.has(id)));
   assert.ok(b.positions.every(p=>!p.observed&&!p.scoreEligible&&p.readyAt===f.readyAt));
   assert.ok(b.positions.every(p=>log.some(s=>s.t===p.t&&s.predicted&&s.trackId===b.trackId)));
  }
  log.push(track);
 }
 return {log,result:stream.finish()};
}
test('forecast remains attached to the measured flight until delayed refit',()=>{
 const {result,log}=replay((f,d)=>{if(d>-.28&&d<-.21)f.candidates=[];});
 assert.equal(result.points.length,1);
 const recovered=log.find(q=>q.bridge);
 assert.ok(recovered.attemptId);
 assert.ok(recovered.velocity.every(Number.isFinite));
 assert.ok(recovered.bridge.positions.length>=3);
 assert.equal(result.tracking.flow.bridgedEstimates,1);
});
for(const [name,edit] of Object.entries({
 long(f,d){if(d>-.34&&d<-.18)f.candidates=[];},
 changed(f,d){
  if(d>-.28&&d<-.21)f.candidates=[];
  if(d>=-.21&&d<-.16)for(const r of f.candidates)r.direction[1]+=.22;
 },
 withheld(f,d){if(d>-.28)f.candidates=[];},
 hiddenImpact(f,d){if(d>-.06&&d<.06)f.candidates=[];}
}))test('no estimated point from '+name+' evidence',()=>{
 const {result}=replay(edit);
 assert.equal(result.points.length,0);
 assert.equal(result.verifiedPoints,0);
});
test('opposite stereo pairs can support one crossing without fabricating a contact',()=>{
 const lane=createRecoveryLane({mountSide:1}),rig=camerasForMount(1);
 const passes=[];
 for(let k=0;k<23;k++){
  const t=k/50,d=t-.22;
  const xyz=[5,10+12*d,1.4-4.905*d*d];
  const candidates=Math.abs(d)<.09?[]:pixels(rig,xyz,t,k,0);
  const {track}=lane.push({t,readyAt:t+.04,candidates},{});
  if(track.handoff)passes.push(track.handoff);
 }
 assert.equal(passes.length,1);
 assert.equal(passes[0].observationIds.length,12);
 assert.equal(passes[0].scoreEligible,false);
 assert.equal(passes[0].identityCertified,false);
});

test('PARI pixel replay supplies anonymous serve attempts to the live judge',()=>{
 const {archive}=require('../benchmark/twin/compare-tracking');
 const {before,after}=archive('serve-recovery','next',3850);
 assert.equal(after.frames,before.frames);
 assert.equal(before.serves,0);
 assert.ok(after.serves>0);
 assert.ok(after.retries>0);
 assert.equal(after.verified,0);
 assert.equal(after.points.length,0);
});
