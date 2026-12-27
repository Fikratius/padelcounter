'use strict';
// Convert the pixel detector outputs to the same observation-only stream as
// the net device. No scene, renderer truth, rally times or point decisions.
const fs = require('node:fs');
const path = require('node:path');
const {once} = require('node:events');
const {buildDevice} = require('./replay');

function* packets(device, {fps, matchId, firstServerSide, nearTeam, format='golden', setsToWin=2}) {
  if (![1,-1].includes(firstServerSide) || ![0,1].includes(nearTeam) ||
      !Number.isFinite(fps) || !matchId || typeof matchId !== 'string')
    throw Error('Missing start configuration');
  yield {schema:'swoosh-rays-v1', matchId, clockId:'twin-pixels', fps,
    mountSide:device.mountSide, firstServerSide, nearTeam, start:device.start, format, setsToWin};
  for (const f of device.frames) {
    // Never let a detection arriving after the last video tick settle a point.
    if (f.readyAt > device.end) break;
    if (f.candidates.length > 8) throw Error('Too many candidates for an optical frame');
    const candidates = f.candidates.map(({camera,side,origin,direction,angularSigma,
      observationId,provenance,readyAt}) => ({camera,side,origin,direction,angularSigma,
      observationId,provenance,readyAt}));
    const frame = {t:f.t,readyAt:f.readyAt,candidates};
    if (f.players) {
      // Feet alone do not establish persistent identity after a change of ends.
      frame.players = {t:f.players.t,readyAt:f.players.readyAt,
        players:f.players.players.map(({xy,observed,side}) => ({xy,observed,side}))};
    }
    yield frame;
  }
}

function fromPixels(dir, start, firstServerSide, nearTeam, matchId) {
  const read = name => JSON.parse(fs.readFileSync(path.join(dir,name),'utf8'));
  const video = read('pixels/video.json');
  const tracks = read('tracks.jsonl'); // one worker, one continuous recording
  if (tracks.id !== 'pixels' || tracks.scoreEligible !== false) throw Error('Expected pixel detector output');
  const calibration = JSON.parse(fs.readFileSync(path.join(__dirname,'results/calibration.json'),'utf8'));
  const {device} = buildDevice(video, read('pixels/clock.json'), tracks, start,
    read('feet.json'), calibration);
  return packets(device,{fps:video.fps,firstServerSide,nearTeam,matchId});
}

async function main([dir,start,firstServerSide,nearTeam,matchId]) {
  if (!matchId) throw Error('Expected TWIN_DIR START_SECONDS FIRST_SERVER_SIDE NEAR_TEAM MATCH_ID');
  for (const x of fromPixels(dir,+start,+firstServerSide,+nearTeam,matchId)) {
    if (!process.stdout.write(JSON.stringify(x)+'\n')) await once(process.stdout,'drain');
  }
}
module.exports = {packets,fromPixels};
if (require.main === module) main(process.argv.slice(2)).catch(e => {
  console.error(e.message);
  process.exitCode = 1;
});
