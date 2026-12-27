'use strict';
// Same immutable input for both live sessions. Only detector output, device
// calibration and clocks enter packets(), never the reference scoreboard.
const fs=require('node:fs');
const path=require('node:path');
const {execFileSync}=require('node:child_process');
const {tmpdir}=require('node:os');
const {buildDevice}=require('./replay');
const {packets}=require('./net-stream');
const {createOpticalSession}=require('../../engine/integration/optical-session');
const {frames}=require('../../engine/vision/optical-fixture');

function compare(header,rows,{extended=false}={}){
 const run=enabled=>{
  const session=createOpticalSession(header,extended?{extendedRecovery:enabled}:{integratedRecovery:enabled});
  for(const f of rows)session.push(f);
  const out=session.finish(),{recovery,segmentation,flow}=out.tracking;
  return {...(extended?{bearingHandoffs:recovery.bearingHandoffs,sameSideGaps:recovery.sameSideGaps,
   ticks:recovery.recoveredTicks,linkedCrossings:segmentation.net_crossing_candidate??0,
   linkedFlights:segmentation.recovered_flight_candidate??0,flowContinuations:flow.delayedContinuations??0,
   reasons:recovery.gapReasons}:{}),frames:out.frames,starts:out.exchanges,serves:segmentation.serve_attempt_candidate??0,
   retries:segmentation.serve_retry_candidate??0,handoffs:recovery?.handoffs??0,
   floorBounces:out.fit.bounces,pairedBounces:out.fit.doubleBounce,
   reviews:out.reviews.length,points:out.points.map(p=>({team:p.team,t:p.t})),verified:out.verifiedPoints,
   monoSupport:flow.recoveryContinuationFrames??0,coasts:recovery?.coastFrames??0,
   refittedFrames:recovery?.fixedLagPositions??0,bridges:recovery?.flightBridges??0,
   bridgedEstimates:flow.bridgedEstimates??0};
 };
 return {before:run(false),after:run(true)};
}
function archive(name,id,start,options){
 const root=fs.mkdtempSync(path.join(tmpdir(),'swoosh-compare-'));
 try{
  execFileSync('tar',['-xzf',path.join(__dirname,'results',name,'observations.tar.gz'),'-C',root]);
  const read=file=>JSON.parse(fs.readFileSync(path.join(root,file),'utf8'));
  const video=read(id+'/video.json');
  const {device}=buildDevice(video,read(id+'/clock.json'),read(id+'-tracks.jsonl'),start,
    read(id+'-feet.json'),read('calibration.json'));
  const [header,...rows]=packets(device,{fps:video.fps,firstServerSide:1,nearTeam:0,
    matchId:name,format:'advantage'});
  return compare(header,rows,options);
 }finally{fs.rmSync(root,{recursive:true,force:true});}
}
function synthetic({seed=77,limit=10,loss=true,mountSide=1,extended=false}={}){
 const reference=[];
 const rows=[...frames({seed,limit,mountSide,quantum:.125},p=>reference.push(p))];
 // The fixture uses time solely to inject a controlled loss between impacts.
 if(loss)for(const f of rows)if(reference.some(p=>f.t>p.t-.28&&f.t<p.t-.21))f.candidates=[];
 const result=compare({schema:'swoosh-rays-v1',matchId:'synthetic',clockId:'simulation',
   fps:50,mountSide,firstServerSide:-1,start:0},rows,{extended});
 for(const run of Object.values(result)){
  const used=new Set();
  for(const p of run.points){
   const i=reference.findIndex(r=>Math.abs(p.t-r.t)<.05&&p.team===r.team);
   if(i>=0)used.add(i);
  }
  run.correct=used.size;run.unmatched=run.points.length-used.size;
 }
 return result;
}
if(require.main===module){
 const extended=process.argv.includes('--extended');
 for(const [name,id,t] of [['serve-recovery','next',3850],['both-ends','control',3978],
    ['frozen-28','game28',4087],['continuity-28','game28',4087]]){
  console.log(JSON.stringify({name,...archive(name,id,t,{extended})}));
 }
 for(const loss of [false,true])console.log(JSON.stringify({loss,...synthetic({loss,extended})}));
}
module.exports={archive,compare,synthetic};
