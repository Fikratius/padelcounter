'use strict';
const assert=require('node:assert/strict');
const {pair,archived}=require('../benchmark/plai_ends/replay');
const {selectFrames,verifyRecheck,windows}=require('../engine/integration/rig-recheck');
const {inspect}=require('../benchmark/plai_ends/diagnose');
const folder='../research/plai-cloud-dec24/extended-learning/v3/';
const whole=require(folder+'ten-minute-score.json'),minute=require(folder+'terminal-audit.json');
assert.deepEqual(inspect(whole,minute),require('../benchmark/plai_ends/plai.json'));
const fake=structuredClone(minute);
fake.rallies[1].start+=.02;
assert.throws(()=>inspect(whole,fake),/unmatched serve|offset varies/);
const first=archived('frozen-28'),second=archived('continuity-28');
for(const bad of [{source:'another'},{start:first.start+1},{clock:[]},{calibration:null}]){
  assert.throws(()=>pair(first,{...second,...bad},{nearTeam:0}),/different clip/);
}
const opts={nearTeam:0,allowLowConfidence:true};
const {first:initial,accepted,report}=pair(first,second,opts);
assert.equal(report.rejection,null);
assert.deepEqual([report.unknownBefore,report.unknownAfter,report.changed],[2,0,58]);
assert.deepEqual(windows(initial).map(w=>w.index),[0,4]);
assert.equal(accepted.scoreEligible,false);
assert.equal(accepted.ordinaryPointCount,0);
assert.equal(accepted.officialPoints,null);
assert.equal(accepted.estimatedScore.pointCount,8);
assert.equal(initial.estimatedScore.pointCount,0);
assert.ok(accepted.rallies.every(q=>q.confidence==='low'));
assert.equal(pair(first,second,{nearTeam:0}).accepted.estimatedScore.pointCount,0);
assert.equal(pair(first,first,opts).report.changed,0);
const disputed=structuredClone(initial);
disputed.rallies[0].reason='competing_outcomes';
assert.equal(verifyRecheck(initial,disputed,report.edits),'new_conflict');
const check=structuredClone(accepted);
check.rallies[1].winnerSide*=-1;
assert.equal(verifyRecheck(initial,check,report.edits),'other_ending_changed');
check.rallies[0].evidence.rayIds=['123/C2'];
assert.equal(verifyRecheck(initial,check,report.edits),'no_replacement_support');
check.rallies[0].serve.side*=-1;
assert.equal(verifyRecheck(initial,check,report.edits),'serve_changed');
check.rallies.pop();
assert.equal(verifyRecheck(initial,check,report.edits),'segmentation_changed');
const video={fps:1,count:4,mount:1};
const empty=[-1,-1,0],p=[.5,.5,.9];
const track=row=>({id:'clip',...video,frames:Array(4).fill(row)});
const a=track([p,empty,empty,empty]),b=track([empty,p,empty,empty]);
const selection=selectFrames(a,b,video,0,[{after:0,before:2}]);
assert.deepEqual(selection.tracks.frames,[a.frames[0],b.frames[1],a.frames[2],a.frames[3]]);
assert.deepEqual(selection.edits[0].ticks,[1]);
assert.throws(()=>selectFrames(a,{...b,id:'another'},video,0,[]),/metadata/);
// Read pre-existing reference labels only after all decisions have been made.
const expected=require('../benchmark/twin/results/continuity-28/game28.refined.check.json');
assert.equal(expected.referencePoints,accepted.rallies.length);
for(const [i,row] of expected.rows.entries()){
  const r=accepted.rallies[i];
  assert.equal(r.winnerSide,row.referenceWinner==='top'?-1:1);
  assert.deepEqual(r.displayPoints,row.referencePoints);
  assert.deepEqual(r.games,row.referenceGames);
}
console.log('PASS: two streams, strict isolation, clocks, disputed windows, 8/8 provisional states');
