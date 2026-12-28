'use strict';
// Offline regression on 50 Hz net-camera recordings. No position returned
// here may enter measured evidence, the contact detector or the score.
const {createHash} = require('node:crypto');
const {createReadStream} = require('node:fs');
const {createInterface} = require('node:readline');
const {createOpticalSession} = require('../../engine/integration/optical-session');
const {ray, uniqueStereo} = require('../../engine/vision/ray-flight');
const {solve} = require('../../engine/vision/glass-ray-fit');

const EPS = 1e-8;
const pair = row => row.rays.length === 2;
const distance = (a, b) => Math.hypot(...a.map((x, i) => x - b[i]));
const round = x => +x.toFixed(4);

function inside([x, y, z], side) {
  const d = (y - 10) * side;
  return x >= .0325 && x <= 9.9675 && d >= .0325 && d <= 9.9675 && z >= .0325 && z <= 7;
}

function ballistic(rows, t, side) {
  const samples = rows.flatMap(p => p.rays.map(r => ({t:p.t, r, arc:0})));
  const fit = solve(samples, t, null, false);
  if (!fit || !(fit.sigma <= .35 && fit.chi <= 2.5 && fit.peak <= 4)) return null;
  const speed = Math.hypot(...fit.velocity[0]);
  if (!(speed >= 4 && speed <= 35) || !inside(fit.position, side) ||
      !fit.points.every(p => inside(p, side))) return null;
  return fit;
}

// Same perpendicular error scale as the ray solver, in angular noise units.
function residual(xyz, r) {
  const v = xyz.map((x, i) => x - r.origin[i]);
  const z = v.reduce((sum, x, i) => sum + x * r.direction[i], 0);
  if (!(z > .045)) return Infinity;
  const error = Math.hypot(...v.map((x, i) => x - z * r.direction[i]));
  return error / Math.max(.003, z * r.angularSigma);
}

// Only preceding frames for the causal estimate. The centred estimate
// may wait for another 120 ms. Neither fit sees the two target bearings.
function support(run, i, causal) {
  const t = run[i].t;
  const span = causal ? .24 : .12;
  const before = run.slice(Math.max(0, i - (causal ? 12 : 6)), i).filter(p => t - p.t <= span + EPS);
  if (before.length < 4 || t - before.at(-1).t > .021) return null;
  const anchors = before.filter(pair);
  if (causal) {
    if (before.length < 9 || anchors.length < 6 || t - anchors.at(-1).t > .061) return null;
    return before;
  }
  const after = run.slice(i + 1, i + 7).filter(p => p.t - t <= span + EPS);
  const n = after.filter(pair).length;
  if (after.length < 4 || after[0].t - t > .021 || after.at(-1).readyAt - t > .5 + EPS ||
      n < 2 || anchors.length < 2 || anchors.length + n < 6) return null;
  return before.concat(after);
}

function probe(run, i, causal, metrics) {
  const q = run[i];
  const rows = support(run, i, causal);
  if (!rows) return null;
  const parts = [0, 1].map(k => rows.filter((_, j) => j % 2 === k));
  if (parts.some(ps => ps.filter(pair).length < 3)) return null;
  const fit = ballistic(rows, q.t, q.side);
  if (!fit) return null;
  const [a, b] = parts.map(ps => ballistic(ps, q.t, q.side));
  if (!a || !b || distance(a.position, b.position) > .25 ||
      distance(a.velocity[0], b.velocity[0]) > 3) return null;

  // Measure disagreement before the withheld pair veto, including misses.
  metrics.beforeCheck++;
  if (q.fix) metrics.errors.push(distance(q.fix.xyz, fit.position));
  const worst = Math.max(...[fit, a, b].flatMap(f => q.rays.map(r => residual(f.position, r))));
  if (!(worst <= 2.5)) return null;
  metrics.consistent++;
  if (q.fix) return null; // Never replace a measured position.
  metrics.extra++;
  const depth = Math.abs(fit.position[1] - 10);
  if (depth >= 6.65) metrics.deep++;
  if (depth <= 2.5 && fit.position[2] < .45) metrics.lowNearNet++;
  return {
    t:q.t, readyAt:causal ? q.readyAt : rows.at(-1).readyAt,
    xyz:fit.position, sigma:fit.sigma, worstResidual:worst,
    withheldIds:q.rays.map(r => r.observationId),
    supportIds:rows.flatMap(p => p.rays.map(r => r.observationId)),
    observed:false, confirmed:false, scoreEligible:false
  };
}

function metrics() {
  return {beforeCheck:0, consistent:0, extra:0, deep:0, lowNearNet:0, errors:[]};
}

function summarize({errors, ...counts}) {
  errors.sort((a, b) => a - b);
  const quantile = p => errors.length ? round(errors[Math.ceil(p * errors.length) - 1]) : null;
  return {...counts, disagreementBeforeCheckM:{n:errors.length, median:quantile(.5), p95:quantile(.95)}};
}

function createDepthAudit(header, {details=false}={}) {
  const session = createOpticalSession(header);
  if (header.fps !== 50) throw Error('Expected 50 Hz optical input');
  const counts = {frames:0, pairs:0, measured:0, overlap:0, conflicts:0, uniqueExtra:0};
  const causal = {...metrics(), last80ms:0, lastFrame:0};
  const centred = metrics(), hypotheses = [];
  let run = [], last, watermark;

  function flush() {
    for (let i = 0; i < run.length; i++) {
      const q = run[i];
      if (!pair(q)) continue;
      const past = probe(run, i, true, causal);
      // Post-hoc bins describe ends of observed runs, never rally ends.
      if (past && run.at(-1).t - q.t <= .08 + EPS) causal.last80ms++;
      if (past && i === run.length - 1) causal.lastFrame++;
      const both = probe(run, i, false, centred);
      if (!past && !both) continue;
      // These are counts at acquisition times, not a streaming output.
      if (past && both) {
        counts.overlap++;
        if (distance(past.xyz, both.xyz) > .25) {
          counts.conflicts++;
          continue;
        }
      }
      counts.uniqueExtra++;
      if (details) hypotheses.push({causal:past, centred:both});
    }
    run = [];
  }

  function push(frame) {
    session.push(frame); // Production input firewall, unmodified measurements only.
    const {t, readyAt, candidates} = frame;
    if (t < header.start || readyAt < watermark || readyAt - t > .5 + EPS ||
        (last !== undefined && Math.abs(t - last - .02) > 1e-6)) {
      throw Error('Expected on-time 50 Hz optical packets from START');
    }
    last = t;
    watermark = readyAt;
    counts.frames++;
    if (!candidates.length) return;
    const side = candidates[0].side;
    if (candidates.length > 2 || candidates.some(r => r.side !== side) ||
        new Set(candidates.map(r => r.camera)).size !== candidates.length) {
      flush();
      return;
    }
    if (run.length && (side !== run.at(-1).side || t - run.at(-1).t > .045)) flush();
    const fix = uniqueStereo(candidates);
    if (fix) counts.measured++;
    if (candidates.length === 2) counts.pairs++;
    run.push({t, readyAt, side, fix, rays:candidates.map(ray)});
  }

  function finish() {
    session.finish();
    flush();
    return {scoreEligible:false, ...counts, causal:summarize(causal), centred:summarize(centred),
      ...(details ? {hypotheses} : {})};
  }
  return {push, finish};
}

async function audit(file, options) {
  const hash = createHash('sha256');
  const input = createReadStream(file);
  input.on('data', bytes => hash.update(bytes));
  let replay;
  for await (const line of createInterface({input, crlfDelay:Infinity})) {
    if (!line.trim()) continue;
    const packet = JSON.parse(line);
    if (replay) replay.push(packet);
    else replay = createDepthAudit(packet, options);
  }
  if (!replay) throw Error('Empty optical recording');
  return {sha256:hash.digest('hex'), ...replay.finish()};
}

module.exports = {createDepthAudit, audit};
if (require.main === module) {
  const [file, flag] = process.argv.slice(2);
  if (!file || process.argv.length > 4 || (flag && flag !== '--details')) {
    console.error('Usage: node plai-depth-audit.js optical.jsonl [--details]');
    process.exitCode = 2;
  } else {
    audit(file, {details:flag === '--details'}).then(result => console.log(JSON.stringify(result, null, 2)))
      .catch(err => { console.error(err.message); process.exitCode = 1; });
  }
}
