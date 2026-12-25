'use strict';
// Compare two re-extractions without consulting an outcome or a scoreboard.
const fs=require('node:fs');
const path=require('node:path');
const {execFileSync}=require('node:child_process');
const {createHash}=require('node:crypto');
const {isDeepStrictEqual:equal}=require('node:util');
const {buildDevice}=require('../twin/replay');
const {estimateRigGame}=require('../../engine/integration/rig-game');
const {windows,selectFrames,verifyRecheck}=require('../../engine/integration/rig-recheck');
const sha=b=>createHash('sha256').update(b).digest('hex');
const digest=value=>sha(JSON.stringify(value));
const pins={
  'frozen-28':'6cc2cc04e09dc68b44dc426385142ce4213c79eb7dea2c96382c268d29ae0d11',
  'continuity-28':'99bf893a364dec7774ec3d9409247aff75aef5272a538a1ce0c431361952dc70'
};
function archived(name){
  const file=path.join(__dirname,'../twin/results',name,'observations.tar.gz');
  if(!pins[name]||sha(fs.readFileSync(file))!==pins[name])throw Error('archive changed');
  const read=key=>JSON.parse(execFileSync('tar',['-xOzf',file,key],{maxBuffer:2**21}));
  return {source:'PARI-8-Marta-2.8',start:4087,video:read('game28/video.json'),
    clock:read('game28/clock.json'),tracks:read('game28-tracks.jsonl'),
    feet:read('game28-feet.json'),calibration:read('calibration.json')};
}
function pair(primary,alternate,{nearTeam,allowLowConfidence=false}){
  if(typeof allowLowConfidence!=='boolean')throw Error('confidence mode must be boolean');
  if(!primary.source||!['source','start','video','clock','calibration'].every(
    key=>equal(primary[key],alternate[key])))throw Error('different clip or calibration');
  const {video,clock,start,feet,calibration}=primary;
  const run=tracks=>estimateRigGame(buildDevice(video,clock,tracks,start,feet,calibration).device,
    {nearTeam,allowLowConfidence,allowMonoNet:true,departures:true});
  const first=run(primary.tracks);
  const {tracks,edits}=selectFrames(primary.tracks,alternate.tracks,video,start,windows(first));
  const changed=edits.reduce((n,e)=>n+e.ticks.length,0);
  const next=changed?run(tracks):first;
  const rejection=verifyRecheck(first,next,edits);
  const accepted=rejection?first:next;
  return {first,accepted,run,report:{offline:true,scoreEligible:false,confirmed:false,
    source:primary.source,clockSha256:digest(clock),feetSha256:digest(feet),
    originalSha256:digest(primary.tracks),alternateSha256:digest(alternate.tracks),
    proposedSha256:digest(tracks),acceptedSha256:digest(rejection?primary.tracks:tracks),
    ticks:video.count,changed,edits,rejection,originalCredits:first.estimatedScore.pointCount,
    replayCredits:accepted.estimatedScore.pointCount,unknownBefore:first.rallies.filter(r=>!r.winnerSide).length,
    unknownAfter:accepted.rallies.filter(r=>!r.winnerSide).length}};
}
module.exports={pair,archived};
if(require.main===module){
  const out=process.argv[2];
  if(!out)throw Error('expected new private output directory');
  const first=archived('frozen-28'),second=archived('continuity-28');
  const trial=pair(first,second,{nearTeam:0,allowLowConfidence:true});
  const strict=pair(first,second,{nearTeam:0});
  const predictions={first:trial.first,partial:trial.accepted,strict:strict.accepted,
    full:trial.run(second.tracks)};
  fs.mkdirSync(out,{recursive:false});
  const hashes={};
  for(const [k,result] of Object.entries(predictions)){
    const data=JSON.stringify(result)+'\n';
    fs.writeFileSync(path.join(out,k+'.json'),data);
    hashes[k]=sha(data);
  }
  const report={...trial.report,pins,strictCredits:strict.accepted.estimatedScore.pointCount,
    fullAlternateCredits:predictions.full.estimatedScore.pointCount,predictionSha256:hashes};
  fs.writeFileSync(path.join(out,'report.json'),JSON.stringify(report,null,2)+'\n');
  console.log('Changed ticks:',report.changed,'Rejection:',report.rejection,'Credits:',
    report.originalCredits,report.replayCredits,report.fullAlternateCredits,report.strictCredits);
}
