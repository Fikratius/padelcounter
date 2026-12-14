'use strict';
const assert=require('node:assert/strict'),o=require('../../engine/vision/observability'),{createIMMFlightTracker}=require('../../engine/vision/imm-flight');
const P=Array.from({length:6},(_,i)=>Array.from({length:6},(_,j)=>i===j?.0001:0)),near=o.assess([5,12,.76],P),far=o.assess([5,19,.76],P),net=o.assess([5,10,2],P),healthy=Object.fromEntries(o.cameras.map(c=>[c.id,{healthy:true,searched:true,clear:true}]));
assert(near.stereo>.9&&far.weakAny&&net.nearHandoff&&net.weakAny);assert.equal(o.missingPenalty(near,{},.01),0);assert(o.missingPenalty(near,{cameraStatus:healthy},.01)>0);assert.equal(o.missingPenalty(far,{cameraStatus:healthy},.01),0);assert.equal(o.missingPenalty(near,{cameraStatus:healthy,rayEvidence:[{}]},.01),0);
function trial(x,enabled,fps=120){const tr=createIMMFlightTracker({depthMixture:true,observability:enabled});tr.step({t:0,rayEvidence:[]});tr.seedGlassModel({t:0,xyz:[5,x,.9],velocity:[0,0,0],positionSigma:.02,velocitySigma:.1});let kept=0,observed=0,lastTrack=null;for(let i=1;i<=Math.floor(.30*fps);i++){const t=i/fps,q=tr.step({t,rayEvidence:[]});if(q.hypotheses.length){kept=t;lastTrack=q.trackId;}observed+=+!!q.observed;assert(!q.confirmed&&!q.observed&&!q.rayObserved&&!q.stereoObserved);}return {kept,observed,lastTrack,stats:tr.observabilityStats?.()??null};}
const rows=[12,19].flatMap(x=>[60,120].map(fps=>({y:x,fps,baseline:trial(x,false,fps),aware:trial(x,true,fps)})));assert(rows.filter(t=>t.y===19).every(t=>t.aware.kept>t.baseline.kept));assert(rows.filter(t=>t.y===12).every(t=>t.aware.kept===t.baseline.kept));console.log('OBSERVABILITY '+JSON.stringify(rows));

// Two in-frame rays do not imply reliable depth at 7 m.
const mid=o.assess([5,17,.76],P);assert(mid.stereo>.9&&mid.weakStereo);
function reacquire(enabled,fps){
 const tr=createIMMFlightTracker({depthMixture:true,observability:enabled});tr.step({t:0,rayEvidence:[]});tr.seedGlassModel({t:0,xyz:[5,19,.9],velocity:[0,0,0],positionSigma:.02,velocitySigma:.1});
 const t0=.15;
 for(let i=1;i<Math.round(t0*fps);i++){const r=tr.step({t:i/fps,rayEvidence:[]});if(r.observed||r.confirmed)throw Error('fabricated observation');}
 const c=o.cameras.find(c=>c.id==='1:0'),p=[9,0,.9-4.905*t0*t0],r=tr.step({t:t0,rayEvidence:[{camera:c.id,side:c.side,origin:c.o,direction:p.map((v,i)=>v-c.o[i]),angularSigma:.0005}]});
 return {status:r.status,trackId:r.trackId??null,rayObserved:!!r.rayObserved,confirmed:r.confirmed,xyz:r.xyz??null};
}
const reacquisition=[60,120].map(fps=>({fps,baseline:reacquire(false,fps),aware:reacquire(true,fps)}));assert(reacquisition.every(r=>r.aware.trackId===1&&r.aware.rayObserved&&!r.aware.confirmed&&!r.baseline.rayObserved));console.log('OBSERVABILITY_REACQUIRE '+JSON.stringify(reacquisition));
