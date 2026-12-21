'use strict';
const assert=require('node:assert/strict');
const {createLiveRuntime}=require('../engine/integration/live-runtime');
const {route}=require('../engine/integration/recovery-lane');
const {camerasForMount}=require('../engine/vision/observability');
const cs=camerasForMount(1).filter(c=>c.side===1);
const mk=(c,p,t,id)=>({camera:c.id,side:c.side,origin:c.o,direction:[p[1]-10-c.o[0],p[0]-5-c.o[1],p[2]-c.o[2]],angularSigma:.0005,observationId:id,provenance:'input_ray',readyAt:t+.01});
const rays=[...cs.map((c,i)=>mk(c,[5,13,1.3],0,'a'+i)),mk(cs[0],[6,14,2],0,'b')];
assert.equal(route({candidates:rays},{observed:true,observationIds:['a0','a1']}).rays.length,2);
assert.equal(route({candidates:rays},null).rays.length,3);
assert.equal(route({candidates:[...rays,{...rays[2],side:-1}]},{observed:true,observationIds:['a0','a1']}).rays.length,4);
const trace=[],r=createLiveRuntime({integratedRecovery:true,automaticScore:true,monoNetDrop:true,onTrace:q=>trace.push(q),graphPeriod:.5});
for(let i=0;i<30;i++){
 const t=i*.02,p=[5+.2*t,13+2*t,1.3+2*t-4.905*t*t];
 const rs=(i>=8&&i<16?cs.slice(0,1):cs).map(c=>mk(c,p,t,i+'/'+c.id));
 r.push({t,readyAt:t+.03,candidates:rs});
}
const d=r.report();
assert.equal(trace.length,30);
assert.equal(d.pipeline.recovery.frames,30);
assert.equal(d.pipeline.mhtRejected,0);
assert.ok(d.pipeline.recovery.immHypothesisFrames>0);
assert.ok(d.pipeline.recovery.immMonoFrames+d.pipeline.recovery.immAmbiguousFrames>0,JSON.stringify(d.pipeline.recovery));
assert.equal(d.verifiedPoints,0);
assert.equal(d.officialScore,null);
assert.equal(d.pipeline.clockAccepted,d.metrics.receivedRays-d.metrics.lateRays);
assert.ok(trace.every(q=>q.routedRays<=q.clockAccepted));
console.log('Integrated recovery: measured association, conflict preservation, IMM mono continuation, trace accounting, no certified score',JSON.stringify(d.pipeline.recovery));

// The existing mono solver can acquire metric curvature from an exact,
 // long single-camera flight without inventing any second-camera ray.
const monoRuntime=createLiveRuntime({integratedRecovery:true,graphPeriod:.5});
const c=camerasForMount(1).find(q=>q.side===-1);
for(let i=0;i<=24;i++){
 const t=i*.02,p=[5.7+.8*t,4+5*t,2+1.5*t-4.905*t*t];
 const rs=[{...mk(c,p,t,'mono/'+i),angularSigma:.0001}];
 monoRuntime.push({t,readyAt:t+.05,candidates:rs});
}
const md=monoRuntime.report();
assert.ok(md.pipeline.recovery.monoFits>0,JSON.stringify(md.pipeline.recovery));
assert.equal(md.verifiedPoints,0);
assert.equal(md.officialScore,null);
console.log('Integrated pure mono flight solver: existing module invoked, no independent measurement manufactured');
