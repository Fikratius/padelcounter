'use strict';
// Independent of inference. This checks an already exported demo journal,
// never opens a camera stream and never edits or reclassifies the export.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {frames,schedule}=require('../engine/vision/optical-fixture');
const {createEstimatedScoreboard,formatPoints}=require('../engine/integration/basic-scoreboard');
const {scoreJournal}=require('./match-benchmark');

function checkDemo(doc,full){
 const cfg=full?{seed:1319,mountSide:-1}:{seed:173,mountSide:1};
 const reference=[],fixture=schedule(),limit=full?fixture.length:6;
 let ticks=0;
 for(const _ of frames({...cfg,limit,quantum:.5},p=>reference.push(p)))ticks++;
 assert.equal(doc.frames,ticks);
 assert.equal(doc.verifiedPoints,0);
 assert.equal(doc.complete,false);
 assert.equal(doc.scoreEligible,false);
 assert.equal(doc.channel,'video_estimate');
 assert.deepEqual(doc.rules,{format:'advantage',setsToWin:2});
 assert.deepEqual(doc.reviews,[]);
 assert.equal(doc.points.length,limit);
 assert.deepEqual(doc.points,doc.board.pointResults);
 const board=createEstimatedScoreboard({started:true,nearTeam:0});
 const journal=[];
 let k=0,prior=null,maxDelay=0,maxError=0;
 for(const [i,p] of doc.points.entries()){
   if(i&&fixture[i].near!==fixture[i-1].near){
     const change=doc.sideChanges[k++];
     assert(change&&change.source==='player_appearance'&&change.afterPoint===prior.id);
     assert(change.firstSample>prior.readyAt&&change.samples>=3&&change.readyAt<p.t);
     assert.equal(change.nearTeam,fixture[i].near);
     board.submitSideMap(change);
   }
   const ref=reference[i],err=Math.abs(ref.t-p.t),delay=p.readyAt-ref.t;
   assert(p.t>(prior?.t??-1)&&p.readyAt>=p.t&&err<=.085,'timing of point '+(i+1));
   assert(p.estimated&&p.scoreEligible===false&&p.confirmed===false);
   assert.equal(p.team,ref.team,'winner at point '+(i+1));
   assert.equal(p.winnerSide,fixture[i].near===ref.team?-1:1);
   const s=board.submitEstimate(p);
   const expected=scoreJournal(reference.slice(0,i+1),doc.rules);
   for(const key of ['points','games','sets','setScores','tiebreak'])
     assert.deepEqual(s[key],expected[key],key+' after point '+(i+1));
   assert.equal(s.pointCount,i+1);
   assert.equal(s.pointResults.at(-1).team,ref.team);
   assert.equal(s.status==='finished',expected.finished);
   assert.deepEqual(s.displayPoints,formatPoints(expected.points,expected.tiebreak));
   journal.push({point:i+1,referenceTime:ref.t,t:p.t,readyAt:p.readyAt,team:p.team,
     display:s.displayPoints,games:s.games,sets:s.sets,completedSets:s.setScores});
   maxError=Math.max(maxError,err);
   maxDelay=Math.max(maxDelay,delay);
   prior=p;
 }
 assert.equal(k,doc.sideChanges.length);
 assert.equal(doc.provisionalFinished,full);
 const end=board.snapshot();
 for(const key of ['displayPoints','points','games','sets','setScores','tiebreak','status','pointCount'])
   assert.deepEqual(doc.board[key],end[key]);
 return {synthetic:true,certified:false,frames:ticks,checked:journal.length,changes:k,
   setScores:end.setScores,maxTimeErrorSeconds:maxError,maxSimulatedDelaySeconds:maxDelay,journal};
}
if(require.main===module){
 const [file,mode]=process.argv.slice(2);
 assert(file&&['short','full'].includes(mode),'Usage: node benchmark/check-optical-demo.js export.json short|full');
 console.log(JSON.stringify(checkDemo(JSON.parse(fs.readFileSync(file,'utf8')),mode==='full'),null,2));
}
module.exports={checkDemo};
