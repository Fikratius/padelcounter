'use strict';
// The referee sees a roster and contact observations only. This fixture
// never queries the engine to learn who should serve, where or when.
const assert=require('node:assert/strict');
const {replayMatchTimeline}=require('../engine/integration/match-intelligence');
const {scoreJournal}=require('../benchmark/match-benchmark');
const cfg={players:['A','B','C','D'].map((id,i)=>({id,team:i%2})),nearTeam:1,
 teamIds:['red','blue'],rosterVerified:true,startVerified:true,setsToWin:2,rule:'advantage',duration:2000};
const facts={receiverReady:true,receiverAttemptedReturn:false,feetLegal:true,preHitBounceLegal:true,
 preHitBallInBox:true,heightLegal:true,footGrounded:true,missedIntentionalSwing:false,netTouched:false,
 playerHitAfterNet:false,serverTeamBodyHit:false,receiverHitBeforeBounce:false,firstBounce:'correct_box',
 fenceBeforeSecondBounce:false,directDoorExit:false};
const packets=[],expected=[];
let near=1;
function observe(kind,fields={}){
 const t=packets.length+1;
 packets.push({kind,id:'obs'+t,t,readyAt:t+.1,confirmed:true,source:'independent_verified_sensor',
  proof:['fixture'+t],...fields});
}
function changeEnds(){
 near=1-near;
 observe('side_map',{nearTeam:near});
}
function play(server,index,winner,tie=false){
 const servingTeam='AC'.includes(server)?0:1;
 const receiveSide=servingTeam===near?1:-1;
 const court=index%2?'left':'right';
 const n=expected.length,ballId='r'+n;
 const serve=(changes={})=>{
  observe('serve',{playerId:server,court,ballId});
  observe('serve_facts',{ballId,coverageComplete:true,facts:{...facts,...changes}});
 };
 // All attempts for a point reuse a ball. A first or second let
 // preserves the attempt, player and service court.
 if(n%9===0)serve({netTouched:true});
 const second=n%5===0||tie&&index===1;
 if(second){
  serve({firstBounce:'wrong_box'});
  serve({netTouched:true});
 }
 const doubleFault=second&&winner!==servingTeam;
 if(doubleFault)serve({feetLegal:false});
 else {
  serve();
  const contact=(contactKind,side,extra={})=>observe('contact',{contactKind,side,ballId,...extra});
  if(winner!==servingTeam){
   contact('racket',receiveSide,{legalContact:true});
   contact('ground',-receiveSide);
   contact('ground',-receiveSide);
  }else contact('ground',receiveSide);
  observe('rally_end',{ballId,coverageComplete:true});
 }
 expected.push({server,near,court,tie,attempt:second?2:1,team:winner,doubleFault});
}
function games(order,winners,deuce=false){
 for(let g=0;g<order.length;g++){
  const points=deuce&&!g?'01010100':winners[g].repeat(4);
  [...points].forEach((w,i)=>play(order[g],i,Number(w)));
  if(g%2===0)changeEnds();
 }
}
function tieBreak(order,winners){
 assert.equal(winners.length,order.length);
 [...winners].forEach((w,i)=>{
  play(order[i],i,Number(w),true);
  // A tie-break ending on point 12 has one change, never two.
  if((i+1)%6===0||i===winners.length-1)changeEnds();
 });
}
games('ABCDABCDABCD','010101010101',true);
tieBreak('ABBCCDDAABBC','010101010100'); // 7–5
games('BCDABCDABCDA','101010101010');
tieBreak('BCCDDAABBCCDDA','01010101010111'); // 6–8
games('CDABCDAB','01010000');
observe('match_end',{coverageComplete:true,coverageEnd:cfg.duration});
assert.equal(expected.length,158);
assert.equal(packets.filter(e=>e.kind==='side_map').length,21);
for(const e of packets)for(const key of ['winnerSide','winner','teamId','team','points','games','sets','score'])
 assert(!Object.hasOwn(e,key));
const out=replayMatchTimeline(packets,cfg);
assert(out.complete,out.reason);
assert.equal(out.autonomousScoreCertified,false);
assert.equal(out.points.length,expected.length);
assert.deepEqual(out.score,{sets:[2,1],setScores:[[7,6],[6,7],[6,2]]});
for(const [i,p] of out.points.entries()){
 const q=expected[i],s=p.scoreBefore;
 assert.equal(p.teamId,cfg.teamIds[q.team]);
 assert.equal(s.pointId,i+1);
 assert.equal(s.nearTeam,q.near);
 assert.equal(s.sideMapConfirmed,true);
 assert.equal(s.server,q.server);
 assert.equal(s.serviceCourt,q.court);
 assert.equal(s.attempt,q.attempt);
 assert.equal(s.tiebreak,q.tie);
 assert.equal(p.reason,q.doubleFault?'double_fault':'second_bounce');
 const score=scoreJournal(expected.slice(0,i+1),{format:'advantage',setsToWin:2});
 for(const k of ['points','games','sets','tiebreak'])assert.deepEqual(p.scoreAfter[k],score[k],k+' at point '+(i+1));
}
const changes=packets.filter(e=>e.kind==='side_map');
for(const change of changes){
 const missing=replayMatchTimeline(packets.filter(e=>e!==change),cfg);
 assert.equal(missing.score,null);
 assert.equal(missing.reason,'unexpected_serve');
 const wrong=replayMatchTimeline(packets.map(e=>e===change?{...e,nearTeam:1-e.nearTeam}:e),cfg);
 assert.equal(wrong.score,null);
 assert.equal(wrong.reason,'team_mapping_conflict');
}
// At the first change within a tie-break it is still D's turn to serve.
// Change player or square on the second attempt after a first fault.
const tieServe=packets.find(e=>e.kind==='serve'&&e.t>changes[6].t);
assert.equal(tieServe.playerId,'D');
const retry=packets.filter(e=>e.kind==='serve'&&e.ballId==='r0')[2];
for(const [target,patch] of [[tieServe,{playerId:'A'}],[retry,{playerId:'C'}],[retry,{court:'left'}]]){
 const bad=replayMatchTimeline(packets.map(e=>e===target?{...e,...patch}:e),cfg);
 assert.equal(bad.reason,'unexpected_serve');
 assert.equal(bad.score,null);
}
// Counterfactual replay with the same serve. Only change the contacts.
// The score must follow the return, irrespective of the scripted winner.
const end=packets.findIndex(e=>e.kind==='rally_end'),last=packets[end-1];
const returned=[...packets.slice(0,end-1),{...last,contactKind:'racket',legalContact:true},
 {...last,id:'bounce1',t:last.t+.02,side:-last.side},{...last,id:'bounce2',t:last.t+.04,side:-last.side},packets[end]];
assert.equal(replayMatchTimeline(returned,cfg).points[0].teamId,'blue');
console.log('Independent contact fixture: 158 points, 3 sets, 2 tie-breaks, 21 changes of ends, 42 missing/wrong maps,',
 packets.length,'packets,',expected.filter(p=>p.attempt===2).length,'second serves,',expected.filter(p=>p.doubleFault).length,'double faults');
// Explicit associations are optional for legacy inputs. If present, they
// must agree for every packet, even when the physical ball does not change.
const associated=[];
let attempt=1;
for(const e of packets){
 if(e.ballId==null){associated.push(e);continue;}
 const point=Number(e.ballId.slice(1))+1;
 const pointId=point%3===1?'session/'+point:point%3===2?point:String(point);
 associated.push({...e,pointId,attempt:e.kind==='serve'?String(attempt):attempt});
 if(e.kind==='serve_facts'&&e.facts.firstBounce==='wrong_box')attempt=2;
 if(e.kind==='rally_end'||e.kind==='serve_facts'&&e.facts.feetLegal===false)attempt=1;
}
assert.deepEqual(replayMatchTimeline(associated,cfg).score,out.score);
assert.deepEqual(replayMatchTimeline(packets.map(e=>({...e,pointId:null,attempt:null})),cfg).score,out.score);
const cases=[
 ['serve','r0',{attempt:2}],['serve_facts','r0',{attempt:1}],
 ['contact','r0',{attempt:1}],['rally_end','r0',{attempt:1}],
 ['serve_facts','r0',{pointId:'other'}],['serve','r1',{pointId:'session/1'}],
 ['contact','r1',{pointId:1}],['rally_end','r2',{pointId:'2'}]
];
for(const [kind,ballId,patch] of cases){
 const target=associated.filter(e=>e.kind===kind&&e.ballId===ballId).at(kind==='serve'?0:-1);
 assert(target);
 const result=replayMatchTimeline(associated.map(e=>e===target?{...e,...patch}:e),cfg);
 assert.match(result.reason,/^(attempt|point)_association_conflict:/);
 assert.equal(result.score,null);
 assert.equal(result.points.length,Number(ballId.slice(1)));
}
console.log('Verified association checks: omitted, null, numeric, digit string and opaque IDs, 8 contradictions blocked');
