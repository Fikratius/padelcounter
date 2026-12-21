'use strict';
const assert=require('node:assert/strict');
const {fit,tracks,geometry:g}=require('../benchmark/source_vision/pari_mono_rig_pilot');
const a=Array.from({length:18},(_,i)=>{
 const t=i/30,p=[4+3*t,8+9*t,1+3*t-4.905*t*t];
 const c=g.rotation.map(r=>r.reduce((s,v,j)=>s+v*(p[j]-g.center[j]),0));
 return {t,frame:i,x:480+g.focal*c[0]/c[2],y:270+g.focal*c[1]/c[2],p};
});
const q=fit(a);assert.ok(q);
assert.ok(Math.max(...q.points.map((x,i)=>Math.hypot(...x.xyz.map((v,j)=>v-a[i].p[j]))))<1e-5);
assert.ok(q.heldOut<1e-5);
assert.ok(q.readyAt>=a.at(-1).t);
assert.equal(fit(a.map(p=>({...p,x:480,y:270}))),null);
assert.equal(tracks(a.map(p=>[p.t,[],[],[[100,50,5,100,100,100]]])).length,0,'scoreboard mask');
assert.equal(g.mountSide,1);assert.equal(g.baseline,.12);
console.log('PARI mono geometry control, stationary rejection, scoreboard mask and rig checks passed');
const {createLiveRuntime}=require('../engine/integration/live-runtime');
const {camerasForMount}=require('../engine/vision/observability');
function clockCase(playout){
 const runtime=createLiveRuntime({lag:.5});
 const t=1,xyz=[2,0,1.3];
 const candidates=camerasForMount(1).filter(c=>c.side===1).map(c=>({
  camera:c.id,side:c.side,origin:c.o,direction:xyz.map((v,j)=>v-c.o[j]),
  observationId:'clock/'+c.id,angularSigma:.0005,provenance:'input_ray',readyAt:t+.1
 }));
 runtime.push({t,readyAt:t+playout,candidates});
 return runtime.report().metrics;
}
assert.equal(clockCase(.9).lateRays,2);
assert.equal(clockCase(.5).lateRays,0);
assert.equal(clockCase(.5).receivedRays,2);
console.log('PARI playout contract: legacy 900ms drops all; 500ms admits on-time rays');
