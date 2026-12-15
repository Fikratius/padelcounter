'use strict';
const assert=require('node:assert/strict');
const {createLiveRuntime}=require('../engine/integration/live-runtime');
const {camerasForMount}=require('../engine/vision/observability');
const rig=camerasForMount(1);
function run(gap=false,wrongSide=false){
 const r=createLiveRuntime({automaticScore:true,doubleBounceScore:true,estimatedScoreConfig:{started:true,nearTeam:0},graphPeriod:1,graphPaths:1});
 let updates=[];
 for(let i=0;i<200;i++){
  const t=i*.02;let p=null,s=1;
  if(i>=10&&i<=19){s=1;p=[4,14-8*(t-.2),1.2-4.905*(t-.2)**2];}
  if(i>=45&&i<=54){s=-1;p=[4,6+8*(t-.9),1.2-4.905*(t-.9)**2];}
  if(i>=65&&i<=111){
   s=wrongSide?-1:1;
   const d=t-1.42,z=d<0?.0325-4*d-4.905*d*d:d<=.4?.0325+1.962*d-4.905*d*d:.0325+1.2*(d-.4)-4.905*(d-.4)**2;
   p=[4+.5*d,10+s*(2+2*d),z];
   if(z<0||gap&&i>=80&&i<=84)p=null;
  }
  const candidates=p?rig.filter(c=>c.side===s).map(c=>({camera:c.id,side:c.side,origin:c.o,direction:[p[1]-10-c.o[0],p[0]-5-c.o[1],p[2]-c.o[2]],angularSigma:.0001,observationId:t+'/'+c.id,provenance:'input_ray',readyAt:t+.01})):[];
  const q=r.push({t,readyAt:t+.05,candidates});
  if(q.autoEstimate&&q.autoEstimate.kind!=='review')updates.push(q.autoEstimate);
 }
 return {updates,report:r.report()};
}
const good=run();
console.log(JSON.stringify({updates:good.updates.map(q=>[q.reason,q.winnerSide]),auto:good.report.automaticScore.counts,seg:good.report.segmentation.counts,bounce:good.report.terminalBounce.counts}));
assert.equal(good.updates.length,1);
assert.equal(good.updates[0].reason,'continuous_double_bounce_after_exchange_estimate');
assert.equal(good.updates[0].winnerSide,-1);
assert.deepEqual(good.report.display.estimatedScore.displayPoints,['15','0']);
assert.equal(good.report.display.ordinaryScore.pointCount,0);
assert.equal(run(true).updates.length,0);
const wrong=run(false,true);assert.equal(wrong.updates.length,0);
assert.equal(good.report.automaticScore.diagnostics.doubleBounce.accepted_estimate,1);
assert.equal(wrong.report.automaticScore.diagnostics.doubleBounce.receiving_side_matches,1);
console.log('Double bounce from measured bearings to estimated display; interrupted arc and wrong receiving side rejected');
