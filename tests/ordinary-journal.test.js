'use strict';
const assert=require('node:assert/strict');
const {createBasicScoreboard,createEstimatedScoreboard,formatPoints}=require('../engine/integration/basic-scoreboard');
const {createOrdinaryJournal}=require('../engine/integration/ordinary-journal');

const initial={started:true,nearTeam:0};
const sensor=(kind,id,t,extra={})=>({kind,id,t,readyAt:t+.1,confirmed:true,source:'independent_verified_sensor',proof:['control:'+id],...extra});
const gap=i=>({id:'p'+i,ballId:'ball'+i,t:i,readyAt:i+.2});
function point(i,winnerSide=-1){
 const id='p'+i,ballId='ball'+i;
 const observation=(kind,t,extra={})=>sensor(kind,id+':'+kind,t,{ballId,observed:true,...extra});
 return {id,ballId,live:observation('live_exchange',i-.4,{lastHitter:-winnerSide}),
  coverage:observation('coverage',i+.1,{start:i-.4,end:i+.1,complete:true,alternativesComplete:true,gaps:[]}),
  paths:[{initialBounces:0,initialCrossed:false,events:[observation('ground',i,{side:-winnerSide})]}]};
}
function estimate(i,winnerSide=-1){
 return {...gap(i),winnerSide,reason:'synthetic_double_bounce',proof:['rays:'+i]};
}

assert.equal(formatPoints(null),null);
assert.deepEqual(formatPoints([1,2]),['15','30']);
assert.deepEqual(formatPoints([4,4]),['40','40']);
assert.deepEqual(formatPoints([4,5]),['40','AD']);
assert.deepEqual(formatPoints([4,5],true),['4','5']);
assert.throws(()=>formatPoints([-1,0]));

{
 const j=createOrdinaryJournal();
 assert.equal(j.snapshot().status,'await_verified_start');
 assert.equal(j.snapshot().displayPoints,null);
 const pending=j.submitOutcome(point(1),2);
 assert.equal(pending.status,'ordinary_point_resolved');
 assert.equal(pending.applied,false);assert.equal(pending.credited,false);assert.equal(pending.scoreEligible,false);
 assert.deepEqual(pending.scoreState.pendingIds,['p1']);
 const start=sensor('match_start','start',0,{readyAt:2.5});
 assert.throws(()=>j.submit(start,2),/unavailable/);
 assert.throws(()=>j.submit({...start,source:'video_estimate'}),/unverified/);
 assert.throws(()=>j.submit({...start,proof:[' ']}),/unverified/);
 assert.equal(j.submit(start,3).status,'await_side_map');
 const side=sensor('side_map','s0',.1,{readyAt:3,nearTeam:1});
 assert.throws(()=>j.submit({...side,confirmed:false}),/unverified/);
 assert.throws(()=>j.submit({...side,nearTeam:null}),/unverified/);
 assert.deepEqual(j.submit(side,3).displayPoints,['0','15']);
 assert.equal(j.submit({...side},3).pointCount,1);
 const retry=j.submitOutcome(point(1),3);
 assert.equal(retry.applied,false);assert.equal(retry.credited,true);
 assert.equal(j.journal().length,3);
 const history=j.journal();history[0].proof.length=0;
 side.proof.length=0;retry.scoreState.points[1]=0;
 assert.ok(j.journal().every(e=>e.proof.length));assert.deepEqual(j.snapshot().points,[0,1]);
 assert.equal(createBasicScoreboard({started:true}).submit(sensor('side_map','s0',0,{nearTeam:0})).status,'live');
 assert.equal(createBasicScoreboard().submit(sensor('match_start','start',0,{nearTeam:0})).status,'live');
}
{
 const j=createOrdinaryJournal(initial);
 const p1=point(1);
 assert.equal(j.submitOutcome(p1,1).status,'review');
 assert.equal(j.journal().length,0);
 assert.equal(j.submitOutcome(p1,2).applied,true);
 const p2=point(2,1),uncertain={...p2,coverage:{...p2.coverage,gaps:[[1.8,1.9]]}};
 assert.equal(j.submitOutcome(uncertain).scoreState.status,'live'); // No established end.
 const candidate={...p2,coverage:{...p2.coverage,alternativesComplete:false}};
 assert.equal(j.submitOutcome(candidate).status,'ordinary_point_candidate');
 assert.equal(j.journal().length,1);
 assert.throws(()=>j.markGap(gap(2),2),/unavailable/);
 assert.throws(()=>j.markGap({...gap(2),status:'point_end_candidate'}),/known missing/);
 assert.throws(()=>j.markGap({...gap(2),estimated:true}),/known missing/);
 assert.throws(()=>j.submitOutcome({...uncertain,closedPoint:gap(3)}),/mismatched/);
 const unresolved=j.submitOutcome({...uncertain,closedPoint:gap(2)}).scoreState;
 assert.equal(unresolved.status,'review');assert.equal(unresolved.blockedBy,'p2');
 assert.equal(unresolved.reason,'unresolved_score_continuity');
 const queued=j.submitOutcome(point(3));
 assert.equal(queued.applied,false);assert.equal(queued.credited,false);assert.equal(queued.scoreEligible,false);
 assert.deepEqual(queued.scoreState.points,[1,0]);assert.deepEqual(queued.scoreState.pendingIds,['p2','p3']);
 assert.deepEqual(j.submitOutcome(candidate).scoreState,queued.scoreState);
 const fixed=j.submitOutcome(p2);
 assert.equal(fixed.applied,true);assert.equal(fixed.credited,true);
 assert.deepEqual(fixed.scoreState.displayPoints,['30','15']);
 assert.deepEqual(fixed.scoreState.pointResults.map(e=>e.id),['p1','p2','p3']);
 assert.deepEqual(fixed.scoreState.pendingIds,[]);assert.equal(fixed.scoreState.blockedBy,null);
 assert.equal(fixed.scoreState.status,'live');
 assert.equal(j.markGap(gap(2)).status,'live'); // Retried original report.
 assert.equal(j.submitOutcome(point(3)).applied,false);
 assert.equal(j.journal().length,4);
 assert.equal(j.journal()[1].kind,'unresolved_point');
}
{
 // Late report of a missing point rolls back the previously displayed suffix.
 const j=createOrdinaryJournal(initial);
 j.submitOutcome(point(1));j.submitOutcome(point(3));
 assert.equal(j.markGap(gap(2)).pointCount,1);
 j.markGap(gap(4));j.submitOutcome(point(5));
 assert.equal(j.submitOutcome(point(4)).applied,false);
 const replay=j.submitOutcome(point(2)).scoreState;
 assert.equal(replay.pointCount,4);assert.equal(replay.status,'await_side_map');
 assert.deepEqual(replay.games,[1,0]);assert.deepEqual(replay.pendingIds,['p5']);
 assert.equal(j.submit(sensor('side_map','late',5.5,{nearTeam:1})).pointCount,4);
 const mapped=j.submit(sensor('side_map','switch',4.5,{readyAt:6,nearTeam:1}));
 assert.equal(mapped.status,'live');assert.deepEqual(mapped.displayPoints,['0','15']);
 assert.equal(mapped.pointCount,5);assert.equal(mapped.stale,false);
}
{
 const j=createOrdinaryJournal(initial);
 j.submitOutcome(point(1));
 const other=point(1,1);
 assert.equal(j.submitOutcome(other).credited,false);
 assert.equal(j.snapshot().reason,'conflicting_duplicate');
 assert.equal(j.submitOutcome(point(2)).applied,false);assert.equal(j.snapshot().pointCount,1);
 const duplicate=createOrdinaryJournal(initial);
 duplicate.submitOutcome(point(1));
 assert.equal(duplicate.submitOutcome({...point(1),id:'copy'}).scoreState.reason,'duplicate_rally');
 const mismatched=createOrdinaryJournal(initial);
 mismatched.markGap({...gap(1),ballId:'other'});
 assert.equal(mismatched.submitOutcome(point(1)).credited,false);
 assert.equal(mismatched.snapshot().status,'review');
 const crossed=createOrdinaryJournal(initial);
 crossed.markGap({...gap(1),t:3,readyAt:4});crossed.submitOutcome(point(2));
 assert.equal(crossed.submitOutcome(point(1)).scoreState.reason,'conflicting_repair_order');
 const tied=createOrdinaryJournal(initial);
 tied.submitOutcome(point(1));
 const prefix=tied.submit(sensor('side_map','simultaneous',1,{nearTeam:1}));
 assert.equal(prefix.reason,'ambiguous_event_order');assert.equal(prefix.pointCount,0);
 const frozen=createOrdinaryJournal(initial);
 frozen.freeze('connection_lost');assert.equal(frozen.submitOutcome(point(1)).credited,false);
 assert.equal(frozen.snapshot().reason,'connection_lost');
 const outage=createOrdinaryJournal(initial);
 outage.markGap({...gap(1),kind:'coverage_gap'});
 assert.equal(outage.submitOutcome(point(1)).credited,false);
 assert.equal(outage.snapshot().stale,true);
}
{
 const s=createEstimatedScoreboard(initial);
 const first=s.submitEstimate(estimate(1));
 assert.equal(first.mode,'estimated');assert.equal(first.estimated,true);
 assert.equal(first.confirmed,false);assert.equal(first.scoreEligible,false);
 assert.equal(first.pointResults[0].confirmed,false);assert.equal(first.pointResults[0].scoreEligible,false);
 assert.deepEqual(first.displayPoints,['15','0']);
 assert.equal(s.submitEstimate(estimate(1)).pointCount,1);
 assert.equal(s.submitEstimate(estimate(2,1)).pointCount,2);
 assert.equal(s.markGap(gap(3)).stale,true);
 assert.equal(s.submitEstimate(estimate(4)).pointCount,2);
 assert.equal(s.submit,undefined);
 const normal=createOrdinaryJournal(initial);
 assert.throws(()=>normal.submit(estimate(1)));
 assert.equal(normal.submitOutcome(estimate(1)).credited,false);
 assert.throws(()=>s.submitEstimate({...estimate(3),confirmed:true}));
 assert.equal(createBasicScoreboard(initial).submit(estimate(1)).pointCount,0);
 const conflict=createEstimatedScoreboard(initial);
 conflict.submitEstimate(estimate(1));
 assert.equal(conflict.submitEstimate(estimate(1,1)).reason,'conflicting_duplicate');
 const single=createEstimatedScoreboard(initial);
 for(let i=1;i<=4;i++)single.submitEstimate(estimate(i));
 assert.equal(single.snapshot().status,'await_side_map');assert.deepEqual(single.snapshot().games,[1,0]);
 assert.equal(single.submitEstimate(estimate(5)).pointCount,4);
}
{
 // Golden point and a complete tie-break exercise the same shared rules.
 const golden=createOrdinaryJournal({...initial,rule:'golden'});
 for(let i=1;i<=7;i++)golden.submitOutcome(point(i,i%2?-1:1));
 assert.deepEqual(golden.snapshot().games,[1,0]);
 const j=createOrdinaryJournal({...initial,setsToWin:1});
 let i=0,near=0;
 function award(team){
  j.submitOutcome(point(++i,near===team?-1:1));
  if(j.snapshot().status==='await_side_map'){
   near=1-near;j.submit(sensor('side_map','s'+i,i+.2,{nearTeam:near}));
  }
 }
 for(let game=0;game<12;game++)for(let n=0;n<4;n++)award(game%2);
 assert.equal(j.snapshot().tiebreak,true);
 for(let n=0;n<6;n++)award(0);
 assert.deepEqual(j.snapshot().displayPoints,['6','0']);
 award(0);assert.equal(j.snapshot().status,'finished');
 assert.deepEqual(j.snapshot().setScores,[[7,6]]);
}
console.log('Ordinary journal: delayed evidence, gap repair, side mapping, duplicates, estimates, golden point and tie-break passed');

// The provisional lane retains late decisions, but never promotes them.
{
 const s=createEstimatedScoreboard(initial);
 s.submitEstimate(estimate(1,1));
 const e=estimate(2,-1);
 s.markGap({id:e.id,ballId:e.ballId,t:e.t,readyAt:e.readyAt});
 const waiting=s.submitEstimate(estimate(3,1));
 assert.deepEqual(waiting.displayPoints,['0','15']);
 assert.equal(waiting.stale,true);assert.equal(waiting.pendingIds.length,2);
 const fixed=s.submitEstimate({...e,readyAt:4});
 assert.deepEqual(fixed.displayPoints,['15','30']);
 assert.equal(fixed.pointCount,3);assert.equal(fixed.confirmed,false);
 assert.equal(fixed.scoreEligible,false);assert.equal(fixed.pendingIds.length,0);
 assert.equal(s.journal().length,4);
 console.log('Estimated journal: gap, queued later estimate, replay 15–30, no certification');
}
