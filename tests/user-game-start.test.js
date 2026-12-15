'use strict';
const assert=require('node:assert/strict');
const {createLiveRuntime}=require('../engine/integration/live-runtime');
const {camerasForMount}=require('../engine/vision/observability');
const r=createLiveRuntime({automaticScore:true,userGameStartRequired:true,estimatedScoreConfig:{started:false,nearTeam:null},graphPeriod:1,graphPaths:1});
const rig=camerasForMount(1);
function point(base,loser=-1){
 for(let i=0;i<200;i++){
  const t=base+i*.02,d=i*.02-1.24;let p=null,s=loser;
  if(i>=10&&i<=19){s=-loser;p=[6,10+s*(4-8*(i*.02-.2)),1.2-4.905*(i*.02-.2)**2];}
  if(i>=45&&Math.abs(d)>=.055&&d<=.4){s=loser;p=[6+.3*d,10+s*(.0325+(d<0?-7*d:.7*d)),.68+(d<0?-.2:-.5)*d-4.905*d*d];if(p[2]<.0325)p=null;}
  const candidates=p?rig.filter(c=>c.side===s).map(c=>({camera:c.id,side:c.side,origin:c.o,direction:[p[1]-10-c.o[0],p[0]-5-c.o[1],p[2]-c.o[2]],angularSigma:.0005,observationId:t+'/'+c.id,provenance:'input_ray',readyAt:t+.01})):[];
  r.push({t,readyAt:t+.05,candidates});
 }
}
point(0);assert.equal(r.report().automaticScore.counts.frames,0);assert.equal(r.display().estimatedScore.pointCount,0);
assert.throws(()=>r.startGame({id:'bad',t:0,readyAt:0,firstServerSide:-1}));
const s=r.startGame({id:'user-start',t:4,readyAt:4.05,firstServerSide:-1});assert.deepEqual(s.estimatedScore.displayPoints,['0','0']);assert.equal(s.gameStart.source,'user_game_setup');assert.equal(s.gameStart.confirmed,false);
assert.throws(()=>r.startGame({id:'again',t:4,readyAt:4.05,firstServerSide:-1}));
for(let i=0;i<4;i++)point(4+i*4);
assert.deepEqual(r.display().estimatedScore.games,[0,1]);assert.equal(r.display().estimatedScore.nearTeam,null);
r.push({t:20,readyAt:20.05,candidates:[]});
r.submitEstimatedSideMap({id:'swap1',t:20,readyAt:20.05,nearTeam:1});
point(20.02,1);assert.deepEqual(r.display().estimatedScore.displayPoints,['0','15']);assert.equal(r.display().estimatedScore.pointCount,5);
assert.equal(r.display().ordinaryScore.pointCount,0);
assert.equal(r.report().verifiedPoints,0);
console.log('User START: warmup ignored, 0–0 armed, synthetic first game and side-map next point, confirmed lane untouched');
