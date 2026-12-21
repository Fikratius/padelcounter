'use strict';
// Synthetic contract controls. These prove routing and replay, not vision accuracy.
const assert=require('node:assert/strict');
const {createLiveRuntime}=require('../engine/integration/live-runtime');

const config={started:true,nearTeam:0};
const sensor=(kind,t,extra={})=>({kind,id:kind+':'+t,t,readyAt:t+.1,source:'independent_verified_sensor',
 confirmed:true,proof:['control:'+kind+':'+t],...extra});
const frame=(t,ordinaryEvidence=[],estimate=null)=>({t,readyAt:t+.25,candidates:[],ordinaryEvidence,estimate});
const estimate=i=>({id:'guess'+i,ballId:'guess-ball'+i,t:i,readyAt:i+.1,winnerSide:1,reason:'synthetic',proof:['rays:'+i]});
function point(i){
 const ballId='b'+i,observed={ballId,observed:true};
 return {id:'p'+i,ballId,live:sensor('live_exchange',i-.4,{...observed,lastHitter:1}),
  coverage:sensor('coverage',i+.1,{...observed,start:i-.4,end:i+.1,complete:true,alternativesComplete:true,gaps:[]}),
  paths:[{initialBounces:0,initialCrossed:false,events:[sensor('ground',i,{...observed,side:1})]}]};
}

const live=createLiveRuntime({estimatedScoreConfig:config});
const first=live.push(frame(1,[point(1)],estimate(1)));
assert.equal(first.decisions[0].status,'ordinary_point_resolved');
assert.equal(first.decisions[0].applied,false);
assert.equal(first.scoreEligible,false);
assert.equal(live.display().ordinaryScore.status,'await_verified_start');
assert.equal(live.display().ordinaryScore.points,null);
assert.deepEqual(live.display().estimatedScore.displayPoints,['0','15']);

const start=sensor('match_start',0,{readyAt:2});
assert.throws(()=>live.submitOrdinaryStart(start));
live.push(frame(2,[start]));
assert.equal(live.display().ordinaryScore.status,'await_side_map');
const side=sensor('side_map',.1,{readyAt:2.1,nearTeam:0});
assert.throws(()=>live.submitOrdinarySideMap({...side,confirmed:false}));
const gap={kind:'unresolved_point',id:'p2',ballId:'b2',t:2,readyAt:2.2};
live.push(frame(2.2,[side,gap]));
assert.deepEqual(live.display().ordinaryScore.displayPoints,['15','0']);
assert.equal(live.display().ordinaryScore.blockedBy,'p2');

const queued=live.push(frame(3,[point(3)],estimate(1)));
assert.equal(queued.scoreEligible,false);assert.equal(queued.decisions[0].credited,false);
assert.deepEqual(live.display().ordinaryScore.pendingIds,['p2','p3']);
assert.equal(live.display().estimatedScore.pointCount,1);
const repair=live.push(frame(4,[point(2)]));
assert.equal(repair.scoreEligible,true);assert.equal(repair.decisions[0].applied,true);
const restored=live.display().ordinaryScore;
assert.equal(restored.status,'live');assert.deepEqual(restored.displayPoints,['40','0']);
assert.deepEqual(restored.pointResults.map(e=>e.id),['p1','p2','p3']);
assert.equal(live.ordinaryJournal().length,6);
assert.equal(live.submitOrdinaryOutcome(point(2)).applied,false);
assert.equal(live.markOrdinaryGap(gap).status,'live');

const guess=live.display().estimatedScore.pointResults[0];
assert.equal(guess.confirmed,false);assert.equal(guess.scoreEligible,false);
assert.throws(()=>live.submitVerified(guess));
assert.throws(()=>live.submitOrdinaryStart({...guess,kind:'match_start'}));
assert.throws(()=>live.submitOrdinarySideMap({...guess,kind:'side_map',nearTeam:0}));
const candidate=point(5);candidate.coverage.alternativesComplete=false;
const rejected=live.push(frame(5,[guess,estimate(4),candidate]));
assert.equal(rejected.scoreEligible,false);
assert.equal(rejected.decisions.at(-1).status,'ordinary_point_candidate');
assert.ok(rejected.decisions.every(d=>!d.credited&&!d.applied));
assert.deepEqual(live.display().ordinaryScore,restored);
assert.equal(live.display().points,null);
assert.equal(live.report().verifiedPoints,0);
assert.equal(live.report().officialScore,null);

live.push(frame(6,[point(6)],{...gap,id:'estimate-gap',t:6,readyAt:6.1}));
assert.equal(live.display().estimatedScore.status,'review');
assert.equal(live.display().ordinaryScore.status,'await_side_map');
assert.deepEqual(live.display().ordinaryScore.games,[1,0]);
live.submitOrdinarySideMap(sensor('side_map',6.1,{nearTeam:1}));
live.push(frame(7,[point(7)],estimate(7)));
assert.equal(live.display().estimatedScore.pointCount,1);
assert.deepEqual(live.display().ordinaryScore.displayPoints,['0','15']);
live.connectionLost();live.connectionRestored();
live.push(frame(8,[point(8)],estimate(8)));
assert.equal(live.display().ordinaryScore.pointCount,5);
assert.equal(live.display().ordinaryScore.stale,true);assert.equal(live.display().estimatedScore.stale,true);

const disabled=createLiveRuntime({basicScoreConfig:config});
assert.equal(disabled.display().estimatedScore,null);
assert.throws(()=>disabled.push(frame(1,[],estimate(1))));
const future=createLiveRuntime({estimatedScoreConfig:config});
assert.throws(()=>future.push(frame(1,[],{...estimate(1),readyAt:2})));
assert.equal(future.display().estimatedScore.pointCount,0);
assert.equal(future.report().metrics.frames,0);
future.push(frame(1,[],estimate(1)));
assert.equal(future.display().estimatedScore.pointCount,1);
future.push(frame(2,[],{kind:'coverage_gap',id:'lost',t:2,readyAt:2.1}));
assert.equal(future.display().estimatedScore.status,'review');
assert.equal(future.display().ordinaryScore.status,'await_verified_start');
console.log('Live ordinary flow: delayed start, replay, estimator isolation, side changes and disconnect passed');
