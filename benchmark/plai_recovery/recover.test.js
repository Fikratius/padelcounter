'use strict';
const assert=require('node:assert/strict');
const test=require('node:test');
const {recover,report,validate,checkContinuity}=require('./recover');
const queue=require('../../research/plai-cloud-dec24/seed-holdout/review-queue.json');
const clock=require('../../research/plai-cloud-dec24/seed-holdout/clock-evidence.json');
const ledger=require('../../research/plai-cloud-dec24/seed-holdout/holdout-comparison.json');
const at=t=>structuredClone(clock.rows.find(r=>r.t===t));

test('real archive, virtual measurements only: fixed comparison and no points',()=>{
  const result=report();
  assert.deepEqual(result,require('./report.json'));
  assert.equal(result.scope.archivedGeometriesReproduced,19);
  assert.equal(result.scope.distinctDetections,192);
  assert.deepEqual(result.proposals.map(p=>p.tick),[1453,1454]);
  assert.equal(result.original.eligibleTicks,8);
  assert.equal(result.withRecombination.eligibleTicks,10);
  assert.equal(result.withRecombination.longestRun,3);
  assert.equal(result.withRecombination.sevenFixWindows,0);
  assert.equal(result.pointsAwarded,0);
  assert.equal(result.score,null);
  assert.ok([result,...result.proposals].every(r=>r.scoreEligible===false));
});

test('a second proposal from the same camera, opposing halves or a gap cannot create a pair',()=>{
  assert.equal(recover([at(12.46)]).counts.singleView,1);
  assert.equal(recover([at(27.98)]).counts.conflict,1);
  assert.equal(recover([at(28.24)]).counts.conflict,1);
  assert.equal(recover([at(28.98),at(29)]).pairs.length,0);
  assert.equal(checkContinuity(recover([at(25.42),at(29.08)]).pairs).longestRun,1);
});

test('predicted, late, mismatched, duplicate and out-of-order packets fail closed',()=>{
  for(const patch of [{capture:29.04},{arrival:29.27},{arrival:29.05},{camera:1},
    {tick:1449},{predicted:true},{u:1.1},{v:NaN},{probability:0},{onTime:false},{delivered:false}]){
    const row=at(29.06);
    Object.assign(row.evidence[0],patch);
    assert.throws(()=>recover([row]));
  }
  const duplicate=at(29.06);
  duplicate.evidence.push(duplicate.evidence[0]);
  assert.throws(()=>recover([duplicate]),/duplicate/);
  assert.throws(()=>recover([at(29.08),at(29.06)]),/nonmonotonic/);
});

test('detector error, weak baseline and skew rays are rejected',()=>{
  for(const [t,why] of [[12.34,'behind_camera'],[27.92,'small_angle'],
      [29.18,'epipolar'],[30.4,'uncertainty']]){
    assert.equal(recover([at(t)]).pairs[0].reason,why);
  }
});

test('reject changed clip, missing rows or tracker mismatch; never use review or scoreboard labels',()=>{
  assert.throws(()=>validate({...queue,match:'plai-456242152'},clock,ledger));
  assert.throws(()=>validate(queue,{...clock,rows:clock.rows.slice(1)},ledger));
  const copy=structuredClone(clock);
  copy.rows[0].experimental=[];
  assert.throws(()=>validate(queue,copy,ledger));
  const row=at(29.06);
  assert.deepEqual(recover([{...row,review:'arbitrary',winner:0,scoreboard:42}]),recover([row]));
});
