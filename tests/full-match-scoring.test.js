'use strict';
// Synthetic verified-input acceptance test. Not a real match or sensor test.
const assert=require('node:assert/strict');
const {createMatchEngine}=require('../engine/rally/match');
const {replayMatchTimeline}=require('../engine/integration/match-intelligence');
const cfg={players:[{id:'A',team:0},{id:'B',team:1},{id:'C',team:0},{id:'D',team:1}],nearTeam:0,teamIds:['A-team','B-team'],rosterVerified:true,startVerified:true,setsToWin:2,duration:1000};
const facts={receiverReady:true,receiverAttemptedReturn:true,feetLegal:true,preHitBounceLegal:true,preHitBallInBox:true,heightLegal:true,footGrounded:true,missedIntentionalSwing:false,netTouched:false,playerHitAfterNet:false,serverTeamBodyHit:false,receiverHitBeforeBounce:false,firstBounce:'correct_box',fenceBeforeSecondBounce:false,directDoorExit:false};
const events=[],m=createMatchEngine(cfg);let t=0,serial=0;
const add=(kind,extra={})=>{const e={id:'synthetic-'+(++serial),kind,t:++t,readyAt:t+.1,confirmed:true,source:'independent_verified_sensor',proof:['synthetic-control:'+serial],...extra};events.push(e);return e;};
const consume=(e,kind,extra)=>m.consume({...e,kind,...extra});
for(let i=0;i<48;i++){
 let s=m.snapshot();assert.equal(s.phase,'await_serve');
 if(!s.sideMapConfirmed){const e=add('side_map',{nearTeam:s.nearTeam});consume(e,'side_map');s=m.snapshot();}
 const ballId='ball-'+i;
 const a=add('serve',{playerId:s.server,court:s.serviceCourt,ballId});consume(a,'serve');
 const b=add('serve_facts',{ballId,coverageComplete:true,facts});consume(b,'serve_legal');
 const serverSide=s.serverTeam===s.nearTeam?-1:1,team0Side=s.nearTeam===0?-1:1;
 if(serverSide!==team0Side){const e=add('contact',{ballId,contactKind:'racket',side:team0Side,legalContact:true});consume(e,'legal_return',{fromSide:team0Side});add('contact',{ballId,contactKind:'ground',side:-team0Side});}
 const endContact=add('contact',{ballId,contactKind:'ground',side:-team0Side});
 add('rally_end',{ballId,coverageComplete:true});
 consume(endContact,'terminal',{winnerSide:team0Side,reason:'second_bounce'});
}
assert.equal(m.snapshot().phase,'finished');
add('match_end',{coverageComplete:true,coverageEnd:cfg.duration});
const r=replayMatchTimeline(events,cfg);
assert.equal(r.complete,true,JSON.stringify({status:r.status,reason:r.reason,points:r.points.length}));
assert.equal(r.points.length,48);assert.deepEqual(r.score,{sets:[2,0],setScores:[[6,0],[6,0]]});
assert.equal(r.autonomousScoreCertified,false);
const broken=events.filter(e=>e.id!==events.find(e=>e.kind==='serve_facts').id);
assert.equal(replayMatchTimeline(broken,cfg).score,null);
console.log('Synthetic full match: 48 points, 12 games, 2 sets, side changes; missing serve evidence blocks score');

// Live scoreboard contract using the same synthetic verified evidence,
// delivered in availability order. No reference data in camera inference.
const {createLiveRuntime}=require('../engine/integration/live-runtime');
const live=createLiveRuntime({matchConfig:cfg});
let lastId=1,updates=0;
for(const e of events){
 live.push({t:e.t,readyAt:e.readyAt,candidates:[]});
 const d=live.submitVerified(e);
 if(d.pointId>lastId){
  updates++;
  const expected=r.points[updates-1].scoreAfter;
  assert.equal(d.pointId,expected.pointId);
  assert.deepEqual(d.games,expected.games);
  assert.deepEqual(d.sets,expected.sets);
  lastId=d.pointId;
 }
}
assert.equal(updates,48);
assert.equal(live.display().status,'finished');
assert.deepEqual(live.report().officialScore,r.score);
console.log('Live verified-input display: 48 updates, 12 games, 2 sets, no duplicate awards');
