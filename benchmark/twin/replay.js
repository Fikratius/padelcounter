'use strict';
// Experimental replay of pixel detections. No point boundaries or labels.
const fs = require('node:fs');
const path = require('node:path');
const {estimateRigGame} = require('../../engine/integration/rig-game');
const {camerasForMount} = require('../../engine/vision/observability');

const DEADLINE = .20, HISTORY = .10, ANGLE = .25;
const vector = (a, n) => Array.isArray(a) && a.length === n && a.every(Number.isFinite);
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const origin = c => [c.o[1] - 10, c.o[0] - 5, c.o[2]];

// Invert optics.Camera.project, then swap axes into the engine's net-centred
// [length, width, height] frame. Positive length is the far side.
function direction(c, u, v, {width, height}) {
  const x = (u - .5) * width / c.fx, y = (.5 - v) * height / c.fy;
  let a = x, b = y;
  for (let i = 0; i < 8; i++) {
    const k = 1 + c.k1 * Math.min(a * a + b * b, 6);
    a = x / k;
    b = y / k;
  }
  const d = c.f.map((f, j) => f + a * c.r[j] + b * c.up[j]);
  const norm = Math.hypot(...d);
  return [d[1] / norm, d[0] / norm, d[2] / norm];
}

function footFrames(rows, count) {
  const ticks = new Map();
  for (const [i, feet] of rows) {
    if (!Number.isInteger(i) || i < 0 || i >= count || ticks.has(i) || !Array.isArray(feet))
      throw Error('invalid or duplicate foot tick');
    ticks.set(i, feet.map(xy => {
      if (!vector(xy, 2) || xy[0] < 0 || xy[0] > 10 || xy[1] < 0 || xy[1] > 20)
        throw Error('invalid court coordinates at tick ' + i);
      return {xy, observed:true, side:Math.sign(xy[1] - 10)};
    }));
  }
  return ticks;
}

function calibrationFor(calibration) {
  if (!calibration) return () => 1;
  const {schema,split,high,groups} = calibration;
  if (schema!=='twin-sigma-v1'||split!=='val'||!(high>0&&high<1)||
      !['mesh','mesh_high','direct','direct_high'].every(key=>{
        const group=groups?.[key];
        return group&&Number.isInteger(group.n)&&group.n>=0&&Number.isFinite(group.sigmaPx)&&
          group.sigmaPx>0&&(group.n>=100||group.sigmaPx===1);
      })) throw Error('invalid validation calibration');
  return (channel,p) => groups[(channel<2?'mesh':'direct')+(p>high?'_high':'')].sigmaPx;
}

// Near a lens the angular displacement can exceed ANGLE within a single
// exposure. Require two earlier, on-time observations in that same lens,
// consistent angular speed and direction, and a strong current detection.
// No future support or fabricated rays, even across a missing exposure.
function fastArc(history, ray, i) {
  if (ray.probability < .97) return false;
  const prior = [];
  for (const h of history) {
    const matches = h.raw.filter(q => q.camera === ray.camera);
    if (matches.length > 1) return false;
    if (matches.length === 1) prior.push([h.i, matches[0]]);
  }
  if (prior.length < 2) return false;
  const [[a, first], [b, last]] = prior.slice(-2);
  if (first.probability < .75 || last.probability < .90 || i-b > 2) return false;
  // Both arcs share the tangent plane normal to the middle direction.
  const u = first.direction, v = last.direction, w = ray.direction;
  const uv = dot(u,v), vw = dot(v,w);
  const before = Math.acos(Math.min(1,uv))/(b-a);
  const after = Math.acos(Math.min(1,vw))/(i-b);
  if (!(before > .07 && after <= .51 && after > .70*before && after < 1.90*before))
    return false;
  const tangent = (uv*vw-dot(u,w))/Math.sqrt((1-uv*uv)*(1-vw*vw));
  return tangent > .96;
}

function buildDevice(video, clocks, tracks, start, feet = [], calibration=null) {
  const sigma=calibrationFor(calibration);
  const {fps, count, mount, cameras, width, height} = video;
  if (!Number.isFinite(start) || !Number.isInteger(count) || count < 2 ||
      ![width,height,fps].every(x => Number.isFinite(x) && x > 0) ||
      ![-1,1].includes(mount) || cameras.length !== 4 || clocks.length !== 4 ||
      tracks.frames.length !== count || tracks.fps !== fps || tracks.mount !== mount)
    throw Error('incompatible recording or tracks');
  const rig = camerasForMount(mount);
  cameras.forEach((c, j) => {
    const side = j < 2 ? -mount : mount;
    const target = rig.find(r => r.id === c.id);
    if (c.name !== 'C' + (j + 1) || c.id !== side + ':' + (j % 2) || c.side !== side ||
        ![c.o,c.f,c.r,c.up].every(a => vector(a, 3)) ||
        origin(c).some((x, k) => Math.abs(x - target.o[k]) > 1e-6) ||
        !vector([c.fx,c.fy,c.k1], 3) || c.fx <= 0 || c.fy <= 0 || clocks[j].length !== count)
      throw Error('incompatible camera or clock C' + (j + 1));
  });
  const poses = footFrames(feet, count);
  const stats = {fps, ticks:count, deadlineSeconds:DEADLINE, historySeconds:HISTORY,
    maxAngleRadians:ANGLE, dropped:0, late:0, onTimeRays:0, isolatedRays:0, footTicks:poses.size};
  const history = [];
  const frames = tracks.frames.map((row, i) => {
    if (!Array.isArray(row) || row.length !== 4) throw Error('expected four tracks at tick ' + i);
    // Sum in tick units so a deadline exactly at the clip end stays inclusive.
    const tick = i / fps, deadline = (i + DEADLINE * fps) / fps;
    const t = start + tick, readyAt = start + deadline;
    const raw = [];
    row.forEach((point, j) => {
      const [capture, arrival, delivered] = clocks[j][i];
      if (!vector([capture,arrival], 2) || typeof delivered !== 'boolean' || arrival < capture ||
          Math.abs(capture - tick) > .49 / fps) throw Error('invalid packet clock at tick ' + i);
      if (!delivered) { stats.dropped++; return; }
      if (arrival > deadline) { stats.late++; return; }
      const alternatives=Array.isArray(point)&&Array.isArray(point[0])?point:point.length===0?[]:[point];
      alternatives.forEach((point,k)=>{
      if (!vector(point, 3)) throw Error('invalid detection at tick ' + i);
      const [u,v,p] = point;
      if (p === 0) return;
      if (point.some(n => n < 0 || n > 1)) throw Error('unnormalised detection at tick ' + i);
      const c = cameras[j];
      raw.push({camera:c.id, side:c.side, origin:origin(c), direction:direction(c,u,v,video),
        angularSigma:sigma(j,p) / Math.min(c.fx,c.fy),
        observationId:i + '/' + c.name + (k?'/'+k:''), provenance:'input_ray', probability:p,
        capturedAt:start + capture, receivedAt:start + arrival, readyAt});
      });
    });
    // Only earlier ticks can corroborate an observation. Their own packet
    // deadlines have already elapsed by this frame's release time.
    while (history.length && i - history[0].i > HISTORY * fps) history.shift();
    const candidates = raw.filter(r => history.some(h => h.raw.some(q =>
      r.side === q.side && dot(r.direction, q.direction) > Math.cos(ANGLE))) ||
      (tracks.fastArcSupport === true && fps === 30 && width === 640 && height === 400 &&
       raw.filter(q => q.camera === r.camera).length === 1 && fastArc(history, r, i)));
    history.push({i, raw});
    stats.onTimeRays += raw.length;
    stats.isolatedRays += raw.length - candidates.length;
    const frame = {t, readyAt, candidates};
    if (poses.has(i)) frame.players = {t, readyAt, players:poses.get(i)};
    return frame;
  });
  return {device:{start, end:start + count / fps, mountSide:mount, frames}, stats};
}

function replay(episode, file, start, feetFile, {calibrationFile,allowMonoNet=false,nearTeam=0,allowLowConfidence=true,departures=false,physicalAudit=false,recoverDepth=false,validateDepth=false}={}) {
  const id = path.basename(path.resolve(episode));
  const read = name => JSON.parse(fs.readFileSync(name, 'utf8'));
  const rows = fs.readFileSync(file, 'utf8').split(/\r?\n/).filter(s => s.trim())
    .map(s => JSON.parse(s)).filter(r => r.id === id);
  if (rows.length !== 1) throw Error('expected exactly one track record for ' + id);
  const calibration=calibrationFile?read(calibrationFile):null;
  const {device, stats} = buildDevice(read(path.join(episode,'video.json')),
    read(path.join(episode,'clock.json')), rows[0], start, feetFile ? read(feetFile) : [],calibration);
  const result = estimateRigGame(device, {nearTeam,allowMonoNet,allowLowConfidence,departures});
  if(physicalAudit||recoverDepth||validateDepth){
    const {createObserver,auditPhysicalEndings}=require('../../engine/vision/rig-game');
    const released=device.frames.filter(f=>f.readyAt<=device.end);
    const {ball,recoveryFrames}=released.length?createObserver(device)(released):{ball:[],recoveryFrames:[]};
    if(recoverDepth||validateDepth){
      const {auditTrajectoryGaps}=require('./recover-depth');
      result.depthRecovery=auditTrajectoryGaps(ball,{recoveryFrames,validate:validateDepth});
    }
    if(physicalAudit)result.physicalAudit=result.rallies.map((r,i)=>({start:r.start,end:Math.min(result.rallies[i+1]?.start??device.end,r.readyAt),...auditPhysicalEndings(ball.filter(p=>p.t>=r.start&&p.t<Math.min(result.rallies[i+1]?.start??device.end,r.readyAt)&&p.readyAt<=r.readyAt))}));
  }
  if(departures) stats.departures = true;
  if (calibration||allowMonoNet) Object.assign(stats,{calibration,allowMonoNet});
  result.replay = {...stats, id, feetProvided:Boolean(feetFile),
    framesReleased:device.frames.filter(f => f.readyAt <= device.end).length};
  if (!result.diagnostics?.poses) result.replay.warning = 'serviceWindows requires player positions';
  return result;
}

module.exports = {buildDevice, replay};
if (require.main === module) {
  const {values,positionals}=require('node:util').parseArgs({allowPositionals:true,options:{
    feet:{type:'string'},calibration:{type:'string'},'near-team':{type:'string',default:'0'},
    'mono-net':{type:'boolean'},'defer-low':{type:'boolean'},departures:{type:'boolean'},'physical-audit':{type:'boolean'},
    'recover-depth':{type:'boolean'},'validate-depth':{type:'boolean'}
  }});
  const [episode,input,start,output]=positionals;
  if (positionals.length!==4||!start.trim()||!['0','1'].includes(values['near-team']))
    throw Error('expected EPISODE TRACKS.jsonl START_SEC OUT.pred.json [--feet PATH] [--calibration PATH] [--mono-net] [--near-team 0|1] [--defer-low] [--departures] [--physical-audit] [--recover-depth] [--validate-depth]');
  const result = replay(episode,input,Number(start),values.feet,{calibrationFile:values.calibration,
    allowMonoNet:!!values['mono-net'],nearTeam:Number(values['near-team']),allowLowConfidence:!values['defer-low'],
    departures:!!values.departures,physicalAudit:!!values['physical-audit'],
    recoverDepth:!!values['recover-depth'],validateDepth:!!values['validate-depth']});
  fs.writeFileSync(output, JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify({replay:result.replay, diagnostics:result.diagnostics,
    rallies:result.rallies.length, points:result.estimatedScore.pointCount, complete:result.complete}));
}
