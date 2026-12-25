'use strict';
const assert=require('node:assert/strict');
const {createMixedBounceCues}=require('../engine/vision/mixed-bounce-fit');
const {camerasForMount}=require('../engine/vision/observability');
function run({gap=false,free=false,side=1,stereo=false,allowStereoOnly=false}={}){
 const r=createMixedBounceCues({allowStereoOnly}),rig=camerasForMount(1).filter(c=>c.side===side);
 for(let i=0;i<47;i++){
  const t=i*.02,d=t-.12,z=free?.6+.2*t-4.905*t*t:d<0?.0325-4*d-4.905*d*d:d<=.4?.0325+1.962*d-4.905*d*d:.0325+1.2*(d-.4)-4.905*(d-.4)**2,p=[4+.5*t,10+side*(2+2*t),z];
  const cs=(!stereo&&i%3===0?[rig[0]]:rig).map(c=>({camera:c.id,side:c.side,origin:c.o,direction:[p[1]-10-c.o[0],p[0]-5-c.o[1],p[2]-c.o[2]],angularSigma:.0001,observationId:t+'/'+c.id,provenance:'input_ray',readyAt:t+.01}));
  r.push({t,readyAt:t+.05,candidates:z>=0&&!(gap&&i>=15&&i<=19)?cs:[]});
 }
 return r.report();
}
for(const side of [-1,1]){
 const good=run({side});assert.equal(good.counts.doubleBounce,1);
 const e=good.events.find(q=>q.kind==='double_bounce_candidate');assert.equal(e.conditionalWinnerSide,-side);assert(!e.confirmed&&!e.scoreEligible);assert(e.firstBounce.monoFrames>0);
 assert.equal(run({side,gap:true}).counts.doubleBounce,0);
 assert.equal(run({side,free:true}).counts.doubleBounce,0);
}
console.log('Mixed ray double bounce: both halves, missing arc and free flight veto passed');

for(const side of [-1,1]){
 assert.equal(run({side,stereo:true}).counts.scans,0);
 const result=run({side,stereo:true,allowStereoOnly:true});
 assert.equal(result.counts.doubleBounce,1);
 assert.equal(result.events.find(e=>e.kind==='double_bounce_candidate').scoreEligible,false);
 assert.equal(run({side,stereo:true,allowStereoOnly:true,free:true}).counts.doubleBounce,0);
 assert.equal(run({side,stereo:true,allowStereoOnly:true,gap:true}).counts.doubleBounce,0);
}
console.log('Opt-in stereo bearing regression passed');
