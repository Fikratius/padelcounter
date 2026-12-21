'use strict';
const assert=require('node:assert/strict');
const {makeRig,createSensor,opening,channel}=require('../benchmark/source_vision/rig_sensor');
const {uniqueStereo}=require('../engine/vision/ray-flight');
const {createLiveRuntime}=require('../engine/integration/live-runtime');

const take=(xyz,options={},extra={})=>createSensor(options).step({t:1,tick:50,xyz,...extra});
assert.throws(()=>makeRig({mountSide:0}));
assert.throws(()=>makeRig({playout:.55}));
assert.throws(()=>take([5,12,NaN]));
for(const mountSide of [1,-1]){
 const opt={mountSide},rig=makeRig(opt);
 assert.equal(new Set(rig.cameras.map(c=>c.id)).size,4);
 for(const [i,c] of rig.cameras.entries()){
  assert.equal(c.mesh,i<2);
  assert.equal(c.o[0],mountSide*(i<2?.015:.075));
  assert.equal(Math.abs(c.o[1]),.06);
  assert.equal(c.o[2],.76);
  assert.equal(c.side,mountSide*(i<2?-1:1));
  assert.equal(Math.round(Math.acos(c.side*c.f[0])*180/Math.PI),25);
 }
 const mesh=[5,10-3*mountSide,.8],direct=[5,10+3*mountSide,.8];
 const directRays=take(direct,opt).frame.candidates;
 assert.equal(directRays.length,2);
 assert.equal(take(mesh,opt).frame.candidates.length,2);
 assert.equal(take(mesh,{...opt,phaseZ:.008}).frame.candidates.length,0);
 assert.deepEqual(take(direct,{...opt,phaseZ:.008}).frame.candidates,directRays);
 assert.ok(Math.abs(uniqueStereo(directRays).xyz[1]-direct[1])<.2);
 const obstruction=take(direct,opt,{peopleXY:[[5,10+1.5*mountSide]]});
 assert.equal(obstruction.frame.candidates.length,0);
 assert.equal(Object.values(obstruction.diagnostics).filter(q=>q.reason==='body').length,2);
 const c=rig.cameras[0],state=channel(c,0,1,1,rig.opt);
 assert.equal(opening(c,[-mountSide,0,5],c.o,rig.opt,state),0); // intersects white tape
 assert.equal(opening(c,[-mountSide,0,10],c.o,rig.opt,state),1); // above it
 assert.equal(take([5,10,1.3],opt).frame.candidates.length,0);
 assert.equal(take(direct,opt,{sourceReadyAt:1.36}).frame.candidates.length,0);
 assert.equal(take(direct,{...opt,playout:.5},{sourceReadyAt:1.36}).frame.candidates.length,2);
 const frame=take(direct,opt,{peopleXY:[[4.2123,10+mountSide*2.7]],source:true,winnerSide:1,
  ordinaryEvidence:[{kind:'match_start'}],estimate:{kind:'estimate'}}).frame;
 assert.deepEqual(Object.keys(frame).sort(),['candidates','players','readyAt','t']);
 assert.ok(!JSON.stringify(frame).includes('4.2123'));
 for(const r of frame.candidates)assert.deepEqual(Object.keys(r).sort(),
  ['angularSigma','camera','direction','observationId','origin','provenance','readyAt','side']);
 const rt=createLiveRuntime({mountSide,automaticScore:true,estimatedScoreConfig:{started:false,nearTeam:null}});
 rt.push(frame);
 assert.equal(rt.display().points,null);
 assert.equal(rt.display().ordinaryScore.pointCount,0);
 assert.equal(rt.display().estimatedScore.pointCount,0);
}
assert.equal(take([5,13,.8],{drop:1}).frame.candidates.length,0);
assert.equal(take([5,13,.8],{blind:'1:0'}).frame.candidates.length,1);
assert.equal(take([5,13,.8],{requireFour:true}).frame.candidates.length,0);
assert.equal(take([5,18,.8]).frame.candidates.length,0);
assert.equal(take([5,18,.8],{minDiameter:3}).frame.candidates.length,2);
const noBall=take(null);
assert.equal(noBall.frame.candidates.length,0);
assert.equal(noBall.packets.length,4);
const stressed={skew:.003,drop:.03,clutter:.02,vibration:.005};
assert.deepEqual(take([5,7,.8],stressed),take([5,7,.8],stressed));
assert.equal(new Set(take(null,stressed).packets.map(p=>p.t)).size,4);
const cam=createSensor();
cam.step({t:0,tick:0,xyz:null});
assert.throws(()=>cam.step({t:0,tick:1,xyz:null}));
console.log('Single-side rig: mirrored geometry, tape, thread phase, player masks, losses, timing, isolation and determinism passed');
