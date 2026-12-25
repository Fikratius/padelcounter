'use strict';
const assert=require('node:assert/strict');
const {createMatchEngine}=require('../engine/rally/match');
const {judgeService}=require('../engine/rally/fip-service');
const {createLiveRuntime}=require('../engine/integration/live-runtime');
const roster=()=>['A','B','C','D'].map((id,i)=>({id,team:i%2}));
const serve={id:'open',t:1,kind:'serve',playerId:'A',court:'right',ballId:'same',confirmed:true};
const fault={id:'fail1',t:2,kind:'serve_fault',ballId:'same',confirmed:true,attempt:1};
const second={...serve,id:'second',t:3,attempt:2};
const start=()=>{
 const m=createMatchEngine({players:roster()});
 assert.equal(m.consume(serve).phase,'serve');
 return m;
};
const expectBlock=(m,e)=>{
 assert.equal(m.consume(e).phase,'review');
 assert.equal(m.journal().length,0);
};
{
 const players=roster(),m=createMatchEngine({players});
 players[0].team=1;
 players.reverse();
 assert.equal(m.snapshot().serverTeam,0);
 assert.equal(m.snapshot().server,'A');
 // A proposal cannot occupy a verified timestamp, either now or in the future.
 m.consume({...serve,id:'candidate',confirmed:false,t:10});
 m.consume(serve);
 assert.equal(m.consume(Object.fromEntries(Object.entries(serve).reverse())).phase,'serve');
 expectBlock(m,{...serve,court:'left'});
}
expectBlock(start(),{id:'map',kind:'side_map',t:1.5,nearTeam:0,confirmed:true});
expectBlock(start(),{...fault,t:1,kind:'serve_point',proof:['player']});
expectBlock(start(),{...fault,kind:'serve_point',proof:[' ']});
for(const extra of [{attempt:1},{pointId:2}]){
 const m=start();
 const s=m.consume(fault);
 assert.equal(s.attempt,2);
 assert.equal(s.receivingSide,null);
 m.consume(second);
 // The second attempt uses the same ball. An old fault with a new ID
 // and contradictory association must never finish the point.
 expectBlock(m,{...fault,id:'misbound',t:4,attempt:2,...extra});
}
{
 const m=start();
 m.consume(fault);
 m.consume(second);
 assert.equal(m.consume(fault).attempt,2);
 assert.equal(m.journal().length,0);
 const f={...fault,id:'fail2',t:4,attempt:2};
 assert.deepEqual(m.consume(f).points,[0,1]);
 assert.equal(m.consume(f).serviceCourt,'left');
 assert.equal(m.journal().length,1);
}
const notReady={confirmed:true,coverageComplete:true,receiverReady:false};
assert.equal(judgeService(notReady).status,'review');
assert.equal(judgeService({...notReady,receiverAttemptedReturn:false}).status,'let');
assert.equal(judgeService({...notReady,receiverAttemptedReturn:true,feetLegal:false}).status,'fault');
{
 // Mutating the setup supplied by the caller or an earlier display
 // snapshot cannot reassign already credited points.
 const cfg={players:roster(),teamIds:['A-team','B-team'],rosterVerified:true,startVerified:true,nearTeam:0};
 const live=createLiveRuntime({matchConfig:cfg});
 live.push({t:5,readyAt:5,candidates:[]});
 const verified=e=>({...e,source:'independent_verified_sensor',readyAt:e.t,proof:['fixture-'+e.id]});
 live.submitVerified(verified(serve));
 cfg.teamIds.reverse();cfg.players.reverse();cfg.nearTeam=1;
 const facts={...notReady,receiverReady:true,receiverAttemptedReturn:true,feetLegal:false};
 const outcome=(id,t)=>verified({kind:'serve_facts',id,t,ballId:'same',coverageComplete:true,facts,confirmed:true});
 assert.equal(live.submitVerified(outcome('fault1',2)).attempt,2);
 live.submitVerified(verified(second));
 const score=live.submitVerified(outcome('fault2',4));
 assert.equal(score.lastDecision.teamId,'B-team');
 assert.deepEqual(score.points,['0','15']);
 score.lastDecision.teamId='A-team';score.games[0]=12;score.sets[0]=3;
 assert.equal(live.display().lastDecision.teamId,'B-team');
 assert.deepEqual(live.display().sets,[0,0]);
 assert.deepEqual(live.display().games,[0,0]);
 assert.equal(live.report().verifiedPoints,1);
}
console.log('Match guards: clocks, maps, retry identity, attempts, service uncertainty, roster and scoreboard snapshots passed');
