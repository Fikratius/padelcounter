'use strict';
const assert=require('node:assert/strict');
const {createOrdinaryJournal}=require('../engine/integration/ordinary-journal');
const j=createOrdinaryJournal({started:true,nearTeam:0});
function net(i,loserSide){
 const id='point:'+i,ballId='rally:'+i,t=i*2;
 const o=(kind,t,extra={})=>({kind,t,readyAt:t+.1,ballId,observed:true,confirmed:true,source:'independent_verified_sensor',proof:['synthetic:'+kind+':'+t],...extra});
 return {id,ballId,live:o('live_exchange',t-.5,{lastHitter:loserSide}),coverage:o('coverage',t+.1,{start:t-.5,end:t+.1,complete:true,alternativesComplete:true,gaps:[]}),paths:[{initialBounces:0,initialCrossed:false,events:[o('net_ball',t-.15,{side:loserSide}),o('ground',t,{side:loserSide})]}]};
}
const a=net(1,-1),b=net(2,1),c=net(3,-1);
assert.deepEqual(j.submitOutcome(a,3).scoreState.displayPoints,['0','15']);
const gap={kind:'unresolved_point',id:b.id,ballId:b.ballId,t:4,readyAt:4.2};
assert.equal(j.markGap(gap,5).stale,true);
const held=j.submitOutcome(c,7);
assert.equal(held.applied,false);assert.deepEqual(held.scoreState.displayPoints,['0','15']);
assert.deepEqual(held.scoreState.pendingIds,[b.id,c.id]);
const fixed=j.submitOutcome(b,8);
assert.equal(fixed.scoreState.stale,false);assert.deepEqual(fixed.scoreState.displayPoints,['15','30']);
assert.equal(fixed.scoreState.pointCount,3);
assert.equal(j.submitOutcome(c,8).applied,false);
assert.equal(j.snapshot().pointCount,3);
console.log('Exact 0–15 / missed A / B queued / repaired 15–30 regression passed (synthetic sensor facts)');
