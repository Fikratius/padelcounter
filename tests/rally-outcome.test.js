'use strict';
const assert=require('node:assert/strict');
const {evaluate}=require('../engine/integration/rally-outcome');
const {createBasicScoreboard}=require('../engine/integration/basic-scoreboard');
const make=(kind,t,extra={})=>({kind,t,readyAt:t+.1,ballId:'b',observed:true,confirmed:true,source:'independent_verified_sensor',proof:['control:'+t],...extra});
const input={id:'p',ballId:'b',live:make('live_exchange',1,{lastHitter:-1}),coverage:make('coverage',2,{start:1,end:2,complete:true,alternativesComplete:true,gaps:[]}),paths:[{initialBounces:0,initialCrossed:false,events:[make('net_ball',1.3,{side:-1}),make('ground',1.5,{side:-1})]}],asOf:2.2};
const r=evaluate(input);assert.equal(r.winnerSide,1);assert.equal(r.status,'ordinary_point_resolved');
assert.equal(evaluate({...input,live:null}).reason,'live_rally_not_established');
assert.equal(evaluate({...input,coverage:{...input.coverage,gaps:[[1.3,1.4]]}}).reason,'decisive_suffix_not_covered');
assert.equal(evaluate({...input,coverage:{...input.coverage,alternativesComplete:false}}).status,'ordinary_point_candidate');
assert.equal(evaluate({...input,paths:[...input.paths,{initialBounces:0,initialCrossed:false,events:[make('ground',1.5,{side:1})]}]}).reason,'nonterminal_alternative');
assert.equal(evaluate({...input,paths:[...input.paths,{initialBounces:1,initialCrossed:true,events:[make('ground',1.5,{side:1})]}]}).reason,'conflicting_winners');
const c=evaluate({...input,paths:[{initialBounces:0,initialCrossed:true,events:[make('wall',1.5,{side:1})]}]});assert.equal(c.winnerSide,1);
const d=evaluate({...input,paths:[{initialBounces:0,initialCrossed:true,events:[make('ground',1.3,{side:1}),make('ground',1.7,{side:1})]}]});assert.equal(d.winnerSide,-1);
const sb=createBasicScoreboard({started:true,nearTeam:0});
assert.deepEqual(sb.submit(r).points,[0,1]);assert.equal(sb.submit(r).pointCount,1);
assert.equal(sb.submit({...r,id:'p2',t:3,readyAt:3.1}).stale,true);
const full=createBasicScoreboard({started:true,nearTeam:0});
let t=0,map=0;
for(let i=0;i<48;i++){
 const e={...r,id:'point'+i,ballId:'b'+i,t:++t,readyAt:t+.1,winnerSide:map===0?-1:1};
 const q=full.submit(e);
 if(q.nearTeam===null&&q.status!=='finished'){map=1-map;full.submit({id:'side'+i,kind:'side_map',t:++t,readyAt:t+.1,nearTeam:map,confirmed:true,source:'independent_verified_sensor',proof:['synthetic side']});}
}
assert.equal(full.snapshot().pointCount,48);assert.deepEqual(full.snapshot().setScores,[[6,0],[6,0]]);assert.equal(full.snapshot().status,'finished');
console.log('Basic score: ordinary suffix without service facts, net/wall/double bounce, ambiguity, duplicate and 48 point display passed');
const {createLiveRuntime}=require('../engine/integration/live-runtime');
const live=createLiveRuntime({basicScoreConfig:{started:true,nearTeam:0}});
live.push({t:2,readyAt:2.2,candidates:[]});
assert.equal(live.submitOrdinaryOutcome({...input,coverage:{...input.coverage,readyAt:3}}).status,'review');
assert.deepEqual(live.display().ordinaryScore.points,[0,0]);
assert.equal(live.submitOrdinaryOutcome(input).status,'ordinary_point_resolved');
assert.deepEqual(live.display().ordinaryScore.points,[0,1]);
assert.equal(live.display().points,null); // strict referee remains independent
assert.equal(live.markOrdinaryGap().stale,true);
console.log('Live ordinary-score API: local evidence, future rejection, independent strict lane and gap freeze passed');
