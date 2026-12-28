'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const {createDepthAudit} = require('./plai-depth-audit');
const {camerasForMount} = require('../../engine/vision/observability');
const {uniqueStereo} = require('../../engine/vision/ray-flight');

const header = {
  schema:'swoosh-rays-v1', matchId:'depth', clockId:'test', fps:50,
  mountSide:1, firstServerSide:1, start:0
};

// A synthetic free flight, wholly independent of any archived recording.
function flight(depth = 7, lag = .2) {
  const cameras = camerasForMount(1).filter(c => c.side === 1);
  return Array.from({length:19}, (_, i) => {
    const t = i / 50, dt = t - .24, readyAt = t + lag;
    const point = [depth + 8 * dt, 3 * dt, 1 - 1.5 * dt - 4.905 * dt ** 2];
    const candidates = cameras.map(c => ({
      camera:c.id, side:c.side, origin:c.o, direction:point.map((x, j) => x - c.o[j]),
      angularSigma:.000914, observationId:i + '/' + c.id, provenance:'input_ray', readyAt
    }));
    return {t, readyAt, candidates};
  });
}

function run(frames) {
  const audit = createDepthAudit(header, {details:true});
  for (const f of frames) audit.push(f);
  return audit.finish();
}

function target(out) {
  return out.hypotheses.find(h => (h.causal ?? h.centred).t === .24);
}

test('withholds both target rays and counts overlapping fits once', () => {
  const frames = flight();
  const out = run(frames);
  assert.equal(out.scoreEligible, false);
  assert.equal(out.uniqueExtra, out.causal.extra + out.centred.extra - out.overlap - out.conflicts);
  assert.equal(out.uniqueExtra, out.hypotheses.length);
  assert.equal(uniqueStereo(frames[12].candidates), null);
  const {causal, centred} = target(out);
  for (const q of [causal, centred]) {
    assert.equal(q.observed, false);
    assert.equal(q.scoreEligible, false);
    assert.ok(Math.abs(q.xyz[1] - 17) < 1e-6);
    assert.deepEqual(q.withheldIds, frames[12].candidates.map(r => r.observationId));
    assert.ok(q.withheldIds.every(id => !q.supportIds.includes(id)));
  }
  assert.equal(causal.readyAt, frames[12].readyAt);
  assert.equal(centred.readyAt, frames[18].readyAt);
  const prefix = run(frames.slice(0, 13));
  assert.deepEqual(target(prefix).causal, causal);
  assert.equal(target(prefix).centred, null);
  assert.equal(prefix.causal.lastFrame, 1);
});

test('a bad bearing, a missing camera or an empty target vetoes the estimate', () => {
  const frames = flight();
  frames[12].candidates[1].direction[1] += .2;
  assert.equal(target(run(frames)), undefined);
  frames[12].candidates.pop();
  assert.equal(target(run(frames)), undefined);
  frames[12].candidates.pop();
  assert.equal(target(run(frames)), undefined);
});

test('keeps measured positions and denies centred results beyond the lag budget', () => {
  const measured = run(flight(4));
  assert.equal(measured.measured, measured.frames);
  assert.equal(measured.uniqueExtra, 0);
  const delayed = target(run(flight(7, .4)));
  assert.ok(delayed.causal);
  assert.equal(delayed.centred, null);
});

test('production firewall and optical deadlines are enforced', () => {
  assert.throws(() => run([{...flight()[0], winner:1}]), /Unexpected fields/);
  assert.throws(() => run(flight(7, .51)), /on-time/);
  assert.throws(() => createDepthAudit({...header, fps:30}), /50 Hz/);
  const frames = flight();
  frames[1].candidates[0].observationId = frames[0].candidates[0].observationId;
  assert.throws(() => run(frames), /Invalid or unavailable/);
});
