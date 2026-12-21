'use strict';
// Reproduce the online decisions from track triples, packet times, measured poses
// and calibration only. Then verify all result and reference checksums.
const fs=require('node:fs');
const path=require('node:path');
const assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const {buildDevice}=require('./replay');
const {estimateRigGame}=require('../../engine/integration/rig-game');
const {observe,serviceWindows}=require('../../engine/vision/rig-game');
const {serveWindows}=require('../../engine/vision/serve-windows');

function verify(root,clip,departures=false){
  const read=file=>fs.readFileSync(path.join(root,file));
  const json=file=>JSON.parse(read(file));
  const hash=file=>createHash('sha256').update(read(file)).digest('hex');
  const [start,nearTeam]={pari:[3740,0],next:[3850,0],control:[3978,0],game28:[4087,0],holdout:[4630,1]}[clip];
  const video=json(clip+'/video.json'),clock=json(clip+'/clock.json');
  const track=json(clip+'-tracks.jsonl'),feet=json(clip+'-feet.json');
  assert.equal(clip,track.id);
  for(const name of ['winner','kind','truth','events','score','rallies','scene','reference'])
    assert.ok(!(name in track)&&!(name in video));
  const {fps,frames,mount}=track;
  const {device}=buildDevice(video,clock,{fps,frames,mount},start,feet,json('calibration.json'));
  const opts={nearTeam,allowMonoNet:true,departures};
  const predicted=estimateRigGame(device,opts);
  assert.equal(predicted.ordinaryPointCount,0);
  assert.equal(predicted.scoreEligible,false);
  const clipped={...device,frames:device.frames.filter(f=>f.readyAt<=device.end)};
  const {ball,poses}=observe(clipped);
  const trace=[];
  const starts=(departures?serveWindows:serviceWindows)(ball,poses,trace);
  assert.deepEqual(starts.map(s=>s.start),predicted.rallies.flatMap(r=>
    r.serve.restart?[r.serve.restart.previous.start,r.start]:[r.start]));
  for (const r of predicted.rallies) {
    if(!r.credited)continue;
    const visible=new Set(clipped.frames.filter(f=>f.readyAt<=r.readyAt).flatMap(f=>f.candidates.map(c=>c.observationId)));
    const launches=[...(r.serve.restart?.previous.attempts??[]),...(r.serve.attempts??[r.serve])];
    for (const id of [...launches.flatMap(a=>[...a.rayIds,...a.preparationRayIds??[]]),
                     ...r.evidence.rayIds,...r.evidence.ignoredRayIds??[]])assert.ok(visible.has(id));
    const poseTimes=new Set(clipped.frames.filter(f=>f.readyAt<=r.readyAt).map(f=>f.players?.t));
    for(const t of [...r.evidence.poseTimes??[],...r.serve.restart?.poseTimes??[]])assert.ok(poseTimes.has(t));
  }
  for(const blank of ['candidates','players']){
    const empty={...device,frames:device.frames.map(f=>({...f,[blank]:blank==='players'?null:[]}))};
    const result=estimateRigGame(empty,opts);
    assert.equal(result.estimatedScore.pointCount,0);
  }
  const prefix=clip+'.refined';
  const stored=json(prefix+'.pred.json');
  delete stored.replay;
  assert.deepEqual(JSON.parse(JSON.stringify(predicted)),stored);
  const checked=json(prefix+'.check.json');
  assert.equal(hash(prefix+'.pred.json'),checked.predictionSha256);
  const result={clip,rawTracksReproduced:true,onlyAvailableEvidence:true,noCreditsWithoutBallOrPlayers:true,
    detectorSHA256:hash('ball/ball.pt'),calibrationSHA256:hash('calibration.json'),
    tracksSHA256:hash(clip+'-tracks.jsonl'),posesSHA256:hash(clip+'-feet.json'),
    poseTicks:poses.length,fullFormationTicks:poses.filter(p=>p.feet.length===4).length,
    startWindows:trace,accepted:starts.length};
  if(departures){
    // Test an unrelated epoch and a changed team mapping. Neither clock
    // origin nor scoreboard ordering should affect court-side decisions.
    const swapped=buildDevice(video,clock,{fps,frames,mount},start+512,feet,json('calibration.json'));
    const other=estimateRigGame(swapped.device,{...opts,nearTeam:1-nearTeam});
    const decisions=a=>a.rallies.map(p=>[p.winnerSide,p.reason,p.credited,
      Math.round((p.start-a.start)*fps),p.t==null?null:Math.round((p.t-a.start)*fps)]);
    assert.deepEqual(decisions(other),decisions(predicted));
    result.clockAndTeamSwapInvariant=true;
    result.departures=starts.flatMap(s=>s.attempts.map(a=>({
      t:a.start,side:a.side,arrivalFrames:ball.filter(p=>p.t>=a.start&&p.t<=a.start+.73&&p.side!==a.side).length
    })));
  }
  fs.writeFileSync(path.join(root,clip+'.verification.json'),JSON.stringify(result,null,2)+'\n');
  console.log(clip,'observed',ball.length,'windows',trace.length,'starts',starts.length);
}
module.exports={verify};
if(require.main===module)verify(process.argv[2],process.argv[3]||'pari',process.argv.includes('--departures'));
