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
assert.throws(()=>r.submitEstimatedSideMap({id:'stale',t:20,readyAt:20.05,nearTeam:0}),/unexpected estimated side change/);
assert.throws(()=>r.submitEstimatedSideMap({id:'early',t:10,readyAt:20.05,nearTeam:1}),/unexpected estimated side change/);
assert.equal(r.display().estimatedScore.status,'await_side_map');
const swap={id:'swap1',t:20,readyAt:20.05,nearTeam:1};
r.submitEstimatedSideMap(swap);
r.submitEstimatedSideMap({...swap});
assert.equal(r.estimatedJournal().filter(e=>e.kind==='side_map').length,1);
point(20.02,1);assert.deepEqual(r.display().estimatedScore.displayPoints,['0','15']);assert.equal(r.display().estimatedScore.pointCount,5);
assert.equal(r.display().ordinaryScore.pointCount,0);
assert.equal(r.report().verifiedPoints,0);
console.log('User START: warmup ignored, 0–0 armed, synthetic first game and side-map next point, confirmed lane untouched');

// Acquisition time, not delivery time, determines which session owns an event.
const setup=()=>{
 const live=createLiveRuntime({automaticScore:true,userGameStartRequired:true,estimatedScoreConfig:{started:false}});
 live.push({t:8,readyAt:8,candidates:[]});
 live.startGame({id:'start',firstServerSide:1,t:10,readyAt:10});
 return live;
};
const estimate=(i,side=-1)=>({id:'p'+i,ballId:'r'+i,t:i,readyAt:i,winnerSide:side,reason:'net_drop',proof:['ray'+i]});
const send=(live,t,e)=>live.push({t,readyAt:t,candidates:[],estimate:e});
{
 const live=setup(),before=live.report();
 for(const kind of ['estimate','coverage_gap','unresolved_point']){
  const old={...estimate(8),kind,readyAt:11};
  assert.throws(()=>send(live,11,old),/before game start/);
 }
 assert.deepEqual(live.report(),before);
 assert.deepEqual(live.estimatedJournal(),[]);
 send(live,11,estimate(10));
 assert.deepEqual(live.display().estimatedScore.displayPoints,['0','15']);
 assert.throws(()=>live.submitEstimatedSideMap({id:'old',t:9,readyAt:11,nearTeam:1}));
 assert.throws(()=>send(live,12,{...estimate(8),readyAt:12}),/before game start/);
 send(live,12,estimate(10));
 assert.equal(live.estimatedJournal().length,1);
 send(live,13,estimate(10,1));
 assert.equal(live.display().estimatedScore.reason,'conflicting_duplicate');
 send(live,14,estimate(14));
 assert.equal(live.display().estimatedScore.pointCount,1);
}
{
 const live=setup();
 send(live,11,estimate(11));
 send(live,12,{...estimate(12),ballId:'r11'});
 assert.equal(live.display().estimatedScore.reason,'duplicate_rally');
 assert.equal(live.display().estimatedScore.pointCount,1);
}
{
 const live=setup(),gap={id:'p12',ballId:'r12',t:12,readyAt:12,kind:'unresolved_point'};
 send(live,11,estimate(11));
 send(live,12,gap);
 send(live,13,estimate(13));
 assert.deepEqual(live.display().estimatedScore.pendingIds,['p12','p13']);
 const repair={...estimate(12,1),readyAt:14};
 assert.throws(()=>send(live,13.5,repair),/unavailable/);
 send(live,14,repair);
 send(live,15,repair);
 send(live,16,gap);
 const d=live.display();
 assert.deepEqual(d.estimatedScore.displayPoints,['15','30']);
 assert.deepEqual(d.estimatedScore.pointResults.map(e=>e.id),['p11','p12','p13']);
 assert.equal(live.estimatedJournal().length,4);
 assert.equal(d.ordinaryScore.pointCount,0);
 assert.equal(live.report().verifiedPoints,0);
}
console.log('Delayed warmup, stale side maps, idempotent retries, conflicts, gaps and late in-game repairs passed');
