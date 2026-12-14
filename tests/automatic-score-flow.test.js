'use strict';
const assert=require('node:assert/strict');
const {createLiveRuntime}=require('../engine/integration/live-runtime');
const {camerasForMount}=require('../engine/vision/observability');
const rig=camerasForMount(1);
function test(missingFloor=false,loserSides=[-1,-1,-1,-1]){
 const r=createLiveRuntime({automaticScore:true,estimatedScoreConfig:{started:true,nearTeam:0},graphPeriod:1,graphPaths:1});
 let updates=[];
 for(let point=0;point<loserSides.length;point++){
  const base=point*4,loser=loserSides[point];
  // Opposite-half inward flight, followed by final near-side inward
  // approach and net arrest; ideal synthetic bearings, not image pixels.
  for(let i=0;i<200;i++){
   const t=base+i*.02,d=i*.02-1.24;
   let p=null,s=loser;
   if(i>=10&&i<=19){s=-loser;p=[6,10+s*(4-8*(i*.02-.2)),1.2-.5*9.81*(i*.02-.2)**2];}
   if(i>=45&&Math.abs(d)>=.055&&d<=.4){
    s=loser;p=[6+.3*d,10+s*(.0325+(d<0?-7*d:.7*d)),.68+(d<0?-.2:-.5)*d-4.905*d*d];
    if(p[2]<.0325||(missingFloor===true||missingFloor===point)&&d>.23)p=null;
   }
   const candidates=p?rig.filter(c=>c.side===s).map(c=>({camera:c.id,side:c.side,origin:c.o,direction:[p[1]-10-c.o[0],p[0]-5-c.o[1],p[2]-c.o[2]],angularSigma:.0005,observationId:t+'/'+c.id,provenance:'input_ray',readyAt:t+.01})):[];
   const q=r.push({t,readyAt:t+.05,candidates});
   if(q.autoEstimate&&q.autoEstimate.kind!=='review')updates.push({winner:q.autoEstimate.winnerSide,display:r.display().estimatedScore.displayPoints,games:r.display().estimatedScore.games,pointCount:r.display().estimatedScore.pointCount});
  }
 }
 return {updates,report:r.report()};
}
const q=test();
console.log(JSON.stringify({updates:q.updates,auto:q.report.automaticScore.counts,seg:q.report.segmentation.counts}));
assert.equal(q.updates.length,4);
assert.deepEqual(q.updates.map(u=>u.display),[['0','15'],['0','30'],['0','40'],['0','0']]);
assert.deepEqual(q.updates.at(-1).games,[0,1]);
assert.equal(q.report.display.ordinaryScore.pointCount,0);
const missing=test(true);assert.equal(missing.updates.length,0);
assert(missing.report.automaticScore.counts.reviews>0);
assert.equal(missing.report.display.estimatedScore.stale,true);
console.log('Synthetic observation-to-estimated-display game: four points, missing floor veto, ordinary score untouched');

const mixed=test(false,[-1,1,-1,1,-1,-1]);
assert.deepEqual(mixed.updates.map(u=>u.display),[['0','15'],['15','15'],['15','30'],['30','30'],['30','40'],['0','0']]);
assert.deepEqual(mixed.updates.at(-1).games,[0,1]);
assert.equal(mixed.report.automaticScore.counts.reviews,0);
const interrupted=test(1,[-1,1,-1,-1]);
assert.equal(interrupted.report.display.estimatedScore.stale,true);
assert.equal(interrupted.report.display.estimatedScore.pointCount,1);
assert.deepEqual(interrupted.report.display.estimatedScore.displayPoints,['0','15']);
console.log('Mixed six-point game and missing-middle-point freeze passed');
