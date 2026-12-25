'use strict';
const assert=require('node:assert/strict');
const {createOpticalSession,simulateOpticalFrames}=require('../engine');
const header={schema:'swoosh-rays-v1',matchId:'case',clockId:'clock',fps:50,
  mountSide:1,start:0,firstServerSide:-1};
assert.throws(()=>createOpticalSession({...header,points:[]}));
assert.throws(()=>createOpticalSession({...header,fps:0}));
const input=[...simulateOpticalFrames({seed:173,limit:6,quantum:.5})];
const stream=createOpticalSession(header);
assert.throws(()=>stream.finish());
assert.throws(()=>stream.push({...input[0],estimate:{winnerSide:-1}}));
assert.throws(()=>stream.push({...input[0],ordinaryEvidence:[]}));
assert.throws(()=>stream.push({...input[0],players:{...input[0].players,players:input[0].players.players.map(q=>({...q,team:0}))}}));
stream.push(input[0]);
assert.throws(()=>stream.push(input[0]));
assert.throws(()=>stream.push(input[2]));
let blocked=false,priorId=null,replayBlocked=false;
for(const f of input.slice(1)){
 if(f.candidates.length&&!blocked){
  for(const patch of [{side:0},{readyAt:f.readyAt+1},{predicted:true},{direction:[0,0,0]},{direction:f.candidates[0].direction.map(d=>-d)}]){
   assert.throws(()=>stream.push({...f,candidates:[{...f.candidates[0],...patch}]}));
  }
  blocked=true;
 }
 if(priorId&&!replayBlocked&&f.candidates.length){
  assert.throws(()=>stream.push({...f,candidates:[{...f.candidates[0],observationId:priorId}]}));
  replayBlocked=true;
 }
 stream.push(f);
 priorId=f.candidates[0]?.observationId;
}
assert(blocked&&replayBlocked);
const r=stream.finish();
assert.deepEqual(r.points.map(p=>p.team),[0,0,0,0,0,1]);
assert.deepEqual(r.board.games,[1,0]);
assert.deepEqual(r.board.displayPoints,['15','15']);
assert.equal(r.sideChanges.length,1);
assert.equal(r.verifiedPoints,0);
assert.equal(r.complete,false);
assert(r.points.every(p=>p.confirmed===false && p.scoreEligible===false));
console.log('Optical session: six estimated points, one observed change, no trusted labels on input.');
const {checkDemo}=require('../benchmark/check-optical-demo');
assert.equal(checkDemo(r,false).checked,6);
for(const change of [
 d=>d.points[4].team=1,
 d=>d.points[3].readyAt=0,
 d=>d.sideChanges[0].samples=1,
 d=>d.board.games=[0,1],
 d=>d.scoreEligible=true,
 d=>d.points.splice(1,1)
]){
 const d=JSON.parse(JSON.stringify(r));
 change(d);
 assert.throws(()=>checkDemo(d,false));
}
