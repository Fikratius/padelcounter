'use strict';
const assert=require('node:assert/strict');
const {createEventTimeline,replayMatchTimeline}=require('../engine/integration/match-intelligence');
const cfg={players:[{id:'A',team:0},{id:'B',team:1},{id:'C',team:0},{id:'D',team:1}],nearTeam:0,teamIds:['A-team','B-team'],rosterVerified:true,startVerified:true,setsToWin:1,duration:100};
const facts={receiverReady:true,receiverAttemptedReturn:false,feetLegal:true,preHitBounceLegal:true,preHitBallInBox:true,heightLegal:true,footGrounded:true,missedIntentionalSwing:false,netTouched:false,playerHitAfterNet:false,serverTeamBodyHit:false,receiverHitBeforeBounce:false,firstBounce:'correct_box',fenceBeforeSecondBounce:false,directDoorExit:false};
let serial=0;
const ev=(kind,t,x={})=>({id:'e'+(++serial),kind,t,readyAt:t+.8,source:'independent_verified_sensor',confirmed:true,proof:['raw:'+t],...x});
const serve=(t,ballId='b',court='right',playerId='A')=>ev('serve',t,{playerId,court,ballId});
const outcome=(t,ballId='b',overrides={})=>ev('serve_facts',t,{ballId,coverageComplete:true,facts:{...facts,...overrides}});
const c=(t,contactKind,side,ballId='b',extra={})=>ev('contact',t,{contactKind,side,ballId,...extra});
const end=(t,ballId='b')=>ev('rally_end',t,{ballId,coverageComplete:true});
const run=events=>replayMatchTimeline(events,cfg);
const won=(r,team)=>{assert.equal(r.points.length,1);assert.equal(r.points[0].teamId,team);assert.equal(r.score,null);};
const first=[serve(1),outcome(1.5),c(3,'ground',1),end(3.1)];
// First legal service bounce is counted: next bounce is terminal.
won(run(first),'A-team');
// A late-delivered event remains eligible offline; arbitrary window boundaries do not reset rally.
const tl=createEventTimeline();tl.appendWindow({start:2,end:4,events:first.slice(2)});tl.appendWindow({start:0,end:2,events:first.slice(0,2)});tl.append(first[0]);assert.equal(tl.snapshot().summary.events,4);assert.equal(tl.snapshot().summary.lateOver500ms,4);won(tl.replay(cfg),'A-team');
// Net on return then own-side floor.
won(run([serve(1),outcome(1.5),c(2,'racket',1,'b',{legalContact:true}),c(2.2,'net_ball',1),c(2.5,'ground',1),end(2.6)]),'A-team');
// First fault alone does not award; second fault awards receiver.
assert.equal(run([serve(1),outcome(1.2,'b',{feetLegal:false})]).points.length,0);
won(run([serve(1),outcome(1.2,'b',{feetLegal:false}),serve(2,'b2'),outcome(2.3,'b2',{heightLegal:false})]),'B-team');
// Let does not consume second attempt.
won(run([serve(1),outcome(1.2,'b',{feetLegal:false}),serve(2,'b2'),outcome(2.3,'b2',{netTouched:true}),serve(3,'b3'),outcome(3.2,'b3',{heightLegal:false})]),'B-team');
// Receiver before serve bounce is a direct service point.
won(run([serve(1),outcome(1.2,'b',{receiverHitBeforeBounce:true})]),'A-team');
// Candidate-only event and unknown coverage never become a point.
assert.equal(run([serve(1),outcome(1.5),{...c(3,'ground',1),confirmed:false},end(3.1)]).points.length,0);
assert.equal(run([serve(1),outcome(1.5),c(3,'ground',1),{...end(3.1),coverageComplete:false}]).points.length,0);
assert.equal(run([serve(1),outcome(1.5),ev('coverage_gap',2),c(3,'ground',1),end(3.1)]).reason.startsWith('unresolved_coverage_gap'),true);
assert.equal(run([serve(1),outcome(1.5),c(3,'ground',1,'wrong'),end(3.1)]).points.length,0);
assert.equal(run([{...serve(1),source:'prediction'}]).reason.startsWith('invalid_verified_provenance'),true);
assert.equal(replayMatchTimeline(first,{...cfg,rosterVerified:false}).points.length,0);
assert.throws(()=>tl.append({...first[0],playerId:'wrong'}));
const many=[];
for(let i=0;i<4;i++){const t=5*i+1,b='b'+i;many.push(serve(t,b,i%2?'left':'right'),outcome(t+.5,b),c(t+1,'ground',1,b),end(t+1.1,b));}
let r=run(many);assert.equal(r.points.length,4);assert.deepEqual(r.confirmedPrefix.games,[1,0]);
// Side change must be independently observed before the next serve.
const next=serve(22,'next','right','B');
assert.equal(run([...many,next]).reason,'unexpected_serve');
r=run([...many,ev('side_map',21,{nearTeam:1}),next,outcome(22.5,'next'),c(23,'ground',1,'next'),end(23.1,'next')]);assert.equal(r.points.length,5);assert.equal(r.points[4].teamId,'B-team');
assert.equal(run([...many,ev('side_map',21,{nearTeam:0})]).reason,'team_mapping_conflict');
console.log('Match intelligence: 15 regression scenarios passed');
