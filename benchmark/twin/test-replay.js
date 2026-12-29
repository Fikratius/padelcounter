'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const {camerasForMount} = require('../../engine/vision/observability');
const {observe} = require('../../engine/vision/rig-game');
const {estimateRigGame} = require('../../engine/integration/rig-game');
const {buildDevice} = require('./replay');

function sample(mount, fps=50) {
  const count = fps, rig = camerasForMount(mount);
  const swap = ([x,y,z]) => [y,x,z];
  const cameras = [0,1,2,3].map(j => {
    const c = rig.find(c => c.id === (j < 2 ? -mount : mount) + ':' + j % 2);
    return {name:'C'+(j+1), id:c.id, side:c.side, o:[c.o[1]+5,c.o[0]+10,c.o[2]],
      f:swap(c.f), r:swap(c.r), up:[0,0,1], fx:448, fy:400, k1:-.02};
  });
  const video = {mount, fps, count, cameras, width:1280, height:800};
  const clocks = cameras.map(() => Array.from({length:count}, (_,i) => [i/fps, i/fps+.03, true]));
  const frames = Array.from({length:count}, () => cameras.map(() => [-1,-1,0]));
  return [video, clocks, {mount,fps,frames}];
}

for (const mount of [1,-1]) test('unprojects distorted observations on mount '+mount, () => {
  const input = sample(mount), [video, , tracks] = input;
  const a = .45, b = -.13, k = 1 - .02*(a*a + b*b);
  for (const i of [0,1]) tracks.frames[i] = video.cameras.map(c =>
    [.5 + c.fx*a*k/video.width, .5 - c.fy*b*k/video.height, .9]);
  const {device} = buildDevice(...input, 3740);
  assert.equal(device.frames[0].candidates.length, 0); // No confirmation from the future or same tick.
  const rays = device.frames[1].candidates;
  assert.equal(rays.length, 4);
  rays.forEach((r,j) => {
    const c = camerasForMount(mount).find(c => c.id === r.camera);
    const d = c.f.map((f,i) => (f + a*c.r[i] + (i===2 ? b : 0)) / Math.hypot(1,a,b));
    assert.equal(r.side, j < 2 ? -mount : mount);
    assert.ok(r.direction.every((x,i) => Math.abs(x-d[i]) < 1e-10));
    assert.ok(r.origin.every((x,i) => Math.abs(x-c.o[i]) < 1e-10));
  });
  assert.equal(observe(device).ambiguous, 1); // Both sides at once, no fabricated track.
});

test('packet clock, filter and sparse feet preserve causal availability', () => {
  const input = sample(1,100), [,clocks,tracks] = input;
  for (const i of [0,1,2,10,21,22]) tracks.frames[i][0] = [.5,.5,.9];
  clocks[0][1] = [.01,.210001,true];
  clocks[0][2] = [.02,.04,false];
  clocks[0][10] = [.099,.30,true];
  tracks.frames[9][2] = [.5,.5,.9]; // Opposite side.
  tracks.frames[23][0] = [.85,.5,.9]; // Outside angular window.
  const {device,stats} = buildDevice(...input, 3740, [[10,[[3,2],[9,17]]]]);
  assert.equal(stats.dropped, 1);
  assert.equal(stats.late, 1);
  assert.deepEqual(device.frames.flatMap((f,i) => f.candidates.length ? [i] : []), [10,22]);
  const [r] = device.frames[10].candidates;
  assert.equal(r.capturedAt, 3740.099);
  assert.equal(r.receivedAt, 3740.30);
  assert.equal(r.readyAt, 3740.30);
  assert.equal(device.frames[80].readyAt, device.end);
  assert.deepEqual(observe(device).poses, [{t:3740.1, feet:[{x:-2,d:8,side:-1},{x:4,d:7,side:1}]}]);
  assert.throws(() => buildDevice(...input, 0, [[1,[]],[1,[]]]), /duplicate/);
});

test('localisation uncertainty depends on validation residuals, confidence and camera path', () => {
  const [video,clock,r]=sample(-1);
  for (const i of [0,1]) r.frames[i]=[.99,.999,.98,1].map(p=>[.5,.5,p]);
  const groups=Object.fromEntries(['mesh','mesh_high','direct','direct_high'].map(
    (key,i)=>[key,{n:200,sigmaPx:1-i*.125}]));
  const calibration={schema:'twin-sigma-v1',split:'val',high:.99,groups};
  const run=cfg=>buildDevice(video,clock,r,0,[],cfg).device.frames[1].candidates;
  assert.deepEqual(run().map(v=>v.angularSigma),Array(4).fill(1/400));
  assert.deepEqual(run(calibration).map(v=>v.angularSigma),[1,.875,.75,.625].map(x=>x/400));
  assert.throws(()=>run({...calibration,split:'test'}),/validation calibration/);
  groups.mesh_high.sigmaPx=0;
  assert.throws(()=>run(calibration),/validation calibration/);
});

test('a plausible serve needs feet and cannot credit a point with no terminal evidence', () => {
  const input = sample(1,100), tracks = input[2];
  for (let i=60; i<80; i++) tracks.frames[i][2] = [.5,.36+(i-60)*.01,.92];
  const feet = [0,10,20].map(i => [i,[[7,2],[3,6],[1,17],[8,18]]]);
  const run = poses => estimateRigGame(buildDevice(...input, 0, poses).device, {nearTeam:0});
  assert.equal(run([]).rallies.length, 0);
  const result = run(feet);
  assert.equal(result.rallies.length, 1);
  assert.equal(result.rallies[0].winnerSide, null);
  assert.equal(result.rallies[0].credited, false);
  assert.equal(result.estimatedScore.pointCount, 0);
});

// Reproduce both serving ends from the archived detections alone. Compare
// to the checked development results only after the replay is complete.
for (const [folder, clip, start, side] of [
  ['serve-recovery','next',3850,-1], ['both-ends','control',3978,1],
  ['continuity-28','game28',4087,-1]
]) test('estimated board from the '+clip+' camera observations', () => {
  const {execFileSync}=require('node:child_process');
  const path=require('node:path');
  const root=path.join(__dirname,'results',folder);
  const read=name=>JSON.parse(execFileSync('tar',
    ['-xOzf',path.join(root,'observations.tar.gz'),name],{maxBuffer:2**21}));
  const {device}=buildDevice(read(clip+'/video.json'),read(clip+'/clock.json'),
    read(clip+'-tracks.jsonl'),start,read(clip+'-feet.json'),read('calibration.json'));
  const result=estimateRigGame(device,{nearTeam:0,departures:true,allowMonoNet:true});
  const checked=require(path.join(root,clip+'.refined.check.json'));
  assert.equal(checked.success,true);
  assert.equal(result.complete,true);
  assert.equal(result.ordinaryPointCount,0);
  assert.equal(result.scoreEligible,false);
  assert.equal(result.rallies.length,checked.referencePoints);
  if(clip==='game28'){
    const retried=result.rallies.filter(p=>p.serve.attempts.length>1);
    assert.equal(retried.length,2);
    const resumed=result.rallies.filter(p=>p.serve.restart);
    assert.equal(resumed.length,1);
    assert.equal(result.rallies.filter(p=>p.serve.method==='short_stereo_departure').length,1);
    assert.equal(result.estimatedScore.pendingIds.length,0);
    for(const p of [...retried,...resumed]){
      const gap=p.coverageGap;
      assert(gap.pausedAt<p.readyAt&&gap.recoveredAt===p.readyAt);
      assert.equal(result.estimatedScore.pointResults.filter(e=>e.id===p.id).length,1);
      const partial=estimateRigGame({...device,end:gap.pausedAt,
        frames:device.frames.filter(f=>f.t<gap.pausedAt)},
        {nearTeam:0,departures:true,allowMonoNet:true});
      assert.deepEqual(partial.estimatedScore.pendingIds,[p.id]);
      assert.equal(partial.estimatedScore.status,'review');
      assert.equal(partial.estimatedScore.pointCount,result.rallies.indexOf(p));
    }
    const strict=estimateRigGame(device,{nearTeam:0,departures:true,allowMonoNet:true,allowLowConfidence:false});
    assert.equal(strict.estimatedScore.pointCount,0);
    assert.equal(strict.ordinaryPointCount,0);
    assert.equal(strict.complete,false);
  }
  for(const [i,row] of result.rallies.entries()){
    assert.equal(row.serve.side,side);
    assert.equal(row.credited,true);
    assert.equal(row.winnerSide,checked.rows[i].referenceWinner==='top'?-1:1);
    assert.deepEqual(row.displayPoints,checked.rows[i].referencePoints);
    assert.deepEqual(row.games,checked.rows[i].referenceGames);
    const next=result.rallies[i+1]?.serve;
    const deadline=(next?.restart?.previous??next)?.attempts[0].start??result.end;
    assert(row.readyAt<=deadline);
  }
});

test('opt-in angular acceleration keeps coherent fast exits using only on-time history', () => {
  function recovered({angles = [-.43, -.23, .09], enabled=true, weak=false,
                      late=false, duplicate=false, missing=false, fps=30} = {}) {
    const [video,clocks,tracks]=sample(1,fps);
    video.width=640;
    video.height=400;
    tracks.fastArcSupport=enabled;
    const lens=video.cameras[3];
    lens.fx=224;
    lens.fy=200;
    const end=missing ? 3 : 2;
    for (let j=0; j<angles.length; j++) {
      const x=Math.tan(angles[j]);
      const u=.5+x*lens.fx*(1+lens.k1*x*x)/video.width;
      const point=[u, .5, j === 2 && weak ? .85 : .999];
      tracks.frames[j === 2 ? end : j][3]=duplicate && j===1 ? [point,point] : point;
    }
    if (late) clocks[3][1][1]=1/fps+.21;
    const {device}=buildDevice(video,clocks,tracks,0);
    assert.equal(device.frames[0].candidates.length,0);
    return device.frames[end].candidates;
  }
  assert.equal(recovered().length,1);
  assert.equal(recovered({missing:true,angles:[-.56,-.36,.18]}).length,1);
  for (const bad of [{enabled:false},{weak:true},{late:true},{duplicate:true},{fps:50},
      {angles:[-.45,-.24,-.77]}, {angles:[-.45,-.41,.05]}, {angles:[-.5,-.3,.28]}])
    assert.deepEqual(recovered(bad),[],JSON.stringify(bad));
});
