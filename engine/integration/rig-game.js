'use strict';
// Replay device frames incrementally on the experimental board only. The
// underlying monocular reconstruction is offline even when replayed in order.
const {analyzeRigGame}=require('../vision/rig-game');
const {createLiveRuntime}=require('./live-runtime');
function estimateRigGame(device,{nearTeam,allowLowConfidence=true,allowMonoNet=false,departures=false}={}){
 const {start,end,mountSide,frames}=device;
 if(![0,1].includes(nearTeam)||!(Number.isFinite(start)&&Number.isFinite(end)&&end>start))throw Error('invalid game setup');
 if(!Array.isArray(frames)||!frames.length||frames.length<2||frames[0].t-start>.5||end-frames.at(-1).t>.5||
  frames.some((q,i)=>!Number.isFinite(q.t)||!Number.isFinite(q.readyAt)||q.t<start||q.t>=end||q.readyAt<q.t||
   i&&(q.t<=frames[i-1].t||q.readyAt<frames[i-1].readyAt||q.t-frames[i-1].t>.15)))throw Error('invalid capture clock or missing frames');
 const rt=createLiveRuntime({estimatedScoreConfig:{started:true,nearTeam}});
 const rallies=[];
 let diagnostics=null,count=0;
 for(let step=1;step<=Math.ceil((end-start)*2);step++){
  const asOf=Math.min(end,start+.5*step);
  while(count<frames.length&&frames[count].readyAt<=asOf)count++;
  if(!count)continue;
  const processed=analyzeRigGame({start,end:frames[count-1].t+.000001,mountSide,frames:frames.slice(0,count)},{allowMonoNet,departures});
  diagnostics=processed.diagnostics;
  for(const [j,q] of processed.rallies.entries()){
   if(rallies.length&&q.start<=rallies.at(-1).start)continue;
   if(q.t==null&&j===processed.rallies.length-1&&asOf<end)continue;
   const ballId='rig/rally/'+(rallies.length+1),id=ballId+'/point';
   const base={id,ballId,t:q.t??q.start,readyAt:asOf,reason:q.reason};
   const uncertain=q.winnerSide==null||!allowLowConfidence&&q.confidence==='low';
   const estimate=uncertain?{...base,kind:'unresolved_point'}:
    {...base,estimated:true,confirmed:false,scoreEligible:false,winnerSide:q.winnerSide,
     proof:[...q.serve.rayIds,...q.evidence.rayIds]};
   const before=rt.display().estimatedScore;
   rt.push({t:base.t,readyAt:asOf,candidates:[],estimate});
   const board=rt.display().estimatedScore;
   const credited=board.pointCount===before.pointCount+1&&board.pointResults.at(-1)?.id===id;
   rallies.push({...q,readyAt:asOf,id,ballId,credited,reviewSuggested:uncertain||q.confidence==='low',
    displayPoints:board.displayPoints,games:board.games,status:board.status});
  }
 }
 const {estimatedScore,ordinaryScore,points}=rt.display();
 return {schema:'rig-pari-game-v1',mode:'offline_scene_prefix_replay',physicalCapture:false,
  start,end,nearTeam,mountSide,allowLowConfidence,diagnostics,rallies,estimatedScore,
  officialPoints:points,ordinaryPointCount:ordinaryScore.pointCount,confirmed:false,scoreEligible:false,
  complete:rallies.length>0&&rallies.every(p=>p.credited)&&estimatedScore.games[0]+estimatedScore.games[1]===1};
}
module.exports={estimateRigGame};
if(require.main===module){
 const fs=require('node:fs');
 const [file,team,output,mode]=process.argv.slice(2);
 const result=estimateRigGame(JSON.parse(fs.readFileSync(file)),{nearTeam:Number(team),allowLowConfidence:mode!=='--defer-low'});
 fs.writeFileSync(output,JSON.stringify(result,null,2)+'\n');
 console.log(result.rallies.map(p=>[p.start,p.t,p.readyAt,p.winnerSide,p.credited,p.displayPoints,p.games]));
}
