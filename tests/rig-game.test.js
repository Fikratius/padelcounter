'use strict';
const assert=require('node:assert/strict');
const {render}=require('../benchmark/source_vision/rig_pari_replay');
const {rejectJumps}=require('../benchmark/source_vision/rig_pari_scene');
const {estimateRigGame}=require('../engine/integration/rig-game');
const scene=require('../benchmark/source_vision/results/rig-pari-20261218/primary.scene.json');
const people=require('../benchmark/source_vision/results/rig-pari-20261218/primary.enhanced.people.json');
const make=(mountSide=1,rotate=false)=>render(scene,people,{options:{mountSide,minDiameter:2.5},rotate}).device;
function estimate(d,opts={}){
 const q=estimateRigGame(d,{nearTeam:0,...opts});
 assert.equal(q.officialPoints,null);
 assert.equal(q.ordinaryPointCount,0);
 assert.equal(q.scoreEligible,false);
 return q;
}
const device=make();
assert.deepEqual(Object.keys(device).sort(),['end','frames','mountSide','start']);
const board=estimate(device);
assert(board.complete);
assert.deepEqual(board.rallies.map(p=>p.displayPoints),[['0','15'],['0','30'],['0','40'],['0','0']]);
assert.deepEqual(board.estimatedScore.games,[0,1]);
assert.equal(board.rallies.filter(p=>p.reviewSuggested).length,2);
assert.equal(estimate(device,{allowLowConfidence:false}).estimatedScore.pointCount,1);
const inputs=new Map(device.frames.flatMap(f=>f.candidates.map(c=>[c.observationId,f.readyAt])));
for(const [i,p] of board.rallies.entries()){
 assert(p.readyAt<(board.rallies[i+1]?.start??device.end));
 for(const id of [...p.evidence.rayIds,...p.serve.rayIds])assert(inputs.get(id)<=p.readyAt);
}
assert(estimate(make(-1)).complete);
const rotated=make(1,true);
assert.deepEqual(estimate(rotated).estimatedScore.games,[1,0]);
// Counterfactual sensor test only. Keep the same server and exchange the
// bearings of two endings. Crediting the serving side blindly must fail.
const altered={...device,frames:device.frames.map((f,i)=>{
 const swap=board.rallies.some((p,j)=>j%2===0&&f.t>p.t-1.25&&f.t<p.t+1.3);
 return swap?{...f,candidates:rotated.frames[i].candidates}:f;
})};
const counter=estimate(altered);
assert.deepEqual(counter.rallies.map(q=>q.serve.side),[1,1,1,1]);
assert.deepEqual(counter.rallies.map(q=>q.winnerSide),[-1,1,-1,1]);
assert.deepEqual(counter.estimatedScore.displayPoints,['30','30']);
assert(!counter.complete);
for(const transform of [
 f=>({...f,candidates:[],winnerSide:1,estimate:{winnerSide:1}}),
 f=>({...f,players:null}),
 f=>({...f,candidates:f.candidates.map(r=>({...r,origin:[0,0,0]}))}),
 f=>({...f,candidates:f.candidates.map(r=>({...r,readyAt:f.readyAt+.05}))})
])assert.equal(estimate({...device,frames:device.frames.map(transform)}).estimatedScore.pointCount,0);
const first=board.rallies[0];
const prefix={...device,end:first.readyAt,frames:device.frames.filter(f=>f.t<first.readyAt)};
assert.deepEqual(estimate(prefix).rallies,[first]);
assert.throws(()=>estimate({...device,frames:device.frames.filter((_,i)=>i<30||i>40)}));
assert.throws(()=>estimate({...device,mountSide:0}));
assert.deepEqual(rejectJumps([[0,[1,1,1]],[.03,[2,11,1]],[.06,[1,2,1]]]),
 [[0,[1,1,1]],[.03,null],[.06,[1,2,1]]]);
console.log('PASS rig game: two mounts, counterfactual endings, prefixes, gaps, untrusted inputs and board isolation');
