'use strict';
// Replay device frames incrementally on the experimental board only. The
// underlying monocular reconstruction is offline even when replayed in order.
const {createObserver,analyzeObservations}=require('../vision/rig-game');
const {createLiveRuntime}=require('./live-runtime');
function attempts(serve){
 return [...(serve.restart?.previous.attempts??[]),...(serve.attempts??[serve])];
}
// stalledAt already requires a five-second absence of active play. Once
// paused, give a delayed ending one more such window to settle. A documented
// second serve or same-box restart can establish a new chain of observations.
function disconnected(pending,launches,t){
 return Boolean(pending && t!=null && t>=pending.pausedAt+5 &&
   !launches.some(a=>a.start>pending.lastObservedAt && a.start<=t));
}
function estimateRigGame(device,{nearTeam,allowLowConfidence=true,allowMonoNet=false,departures=false}={}){
 const {start,end,mountSide,frames}=device;
 if(![0,1].includes(nearTeam)||!(Number.isFinite(start)&&Number.isFinite(end)&&end>start))throw Error('invalid game setup');
 if(!Array.isArray(frames)||!frames.length||frames.length<2||frames[0].t-start>.5||end-frames.at(-1).t>.5||
  frames.some((q,i)=>!Number.isFinite(q.t)||!Number.isFinite(q.readyAt)||q.t<start||q.t>=end||q.readyAt<q.t||
   i&&(q.t<=frames[i-1].t||q.readyAt<frames[i-1].readyAt||q.t-frames[i-1].t>.15)))throw Error('invalid capture clock or missing frames');
 const rt=createLiveRuntime({estimatedScoreConfig:{started:true,nearTeam}});
 const rallies=[];
 const ingest=createObserver(device),cursor={};
 let pending=null;
 let diagnostics=null,count=0,observed;
 for(let step=1;step<=Math.ceil((end-start)*2);step++){
  const asOf=Math.min(end,start+.5*step);
  const firstFrame=count;
  while(count<frames.length&&frames[count].readyAt<=asOf)count++;
  if(count===firstFrame&&(!count||asOf<end))continue;
  if(count!==firstFrame)observed=ingest(frames.slice(firstFrame,count));
  const processed=analyzeObservations(observed,{allowMonoNet,departures,collectDiagnostics:asOf===end},rallies.at(-1)?.start,cursor);
  diagnostics=processed.diagnostics;
  for(const [j,q] of processed.rallies.entries()){
   const launches=attempts(q.serve),first=launches[0].start;
   if(rallies.length&&first<=rallies.at(-1).start)continue;
   const ballId='rig/rally/'+(rallies.length+1),id=ballId+'/point';
   if(pending&&pending.first!==first)throw Error('lost unresolved rally association');
   if(q.t==null&&j===processed.rallies.length-1&&asOf<end){
    // Pause on prolonged loss of coverage. A retry or restart keeps its
    // original ID in the estimated journal. A later distinct rally
    // can never fill the hole by guessing from the next serving flank.
    if(q.lastObservedAt!=null&&!pending){
     const gap={id,ballId,t:first,readyAt:asOf,kind:'unresolved_point',reason:'lost_coverage'};
     rt.push({t:first,readyAt:asOf,candidates:[],estimate:gap});
     pending={first,pausedAt:asOf,lastObservedAt:q.lastObservedAt};
    }
    continue;
   }
   const base={id,ballId,t:q.t??q.start,readyAt:asOf,reason:q.reason};
   const unlinked=disconnected(pending,launches,q.t);
   const uncertain=unlinked||q.winnerSide==null||!allowLowConfidence&&q.confidence==='low';
   const estimate=uncertain?{...base,kind:'unresolved_point'}:
    {...base,estimated:true,confirmed:false,scoreEligible:false,winnerSide:q.winnerSide,
     proof:[...new Set([...launches.flatMap(a=>[...a.rayIds,...a.preparationRayIds??[]]),...q.evidence.rayIds])]};
   const before=rt.display().estimatedScore;
   if(!pending||!uncertain)rt.push({t:base.t,readyAt:asOf,candidates:[],estimate});
   const board=rt.display().estimatedScore;
   const credited=board.pointCount===before.pointCount+1&&board.pointResults.at(-1)?.id===id;
   rallies.push({...q,readyAt:asOf,id,ballId,credited,reviewSuggested:uncertain||q.confidence==='low',
    ...(pending?{coverageGap:{...pending,recoveredAt:credited?asOf:null,
      ...(unlinked?{blockedBy:'ending_after_lost_coverage'}:{})}}:{}),
    displayPoints:board.displayPoints,games:board.games,status:board.status});
   pending=null;
  }
 }
 const {estimatedScore,ordinaryScore,points}=rt.display();
 return {schema:'rig-pari-game-v1',mode:'offline_scene_prefix_replay',physicalCapture:false,
  start,end,nearTeam,mountSide,allowLowConfidence,diagnostics,rallies,estimatedScore,
  officialPoints:points,ordinaryPointCount:ordinaryScore.pointCount,confirmed:false,scoreEligible:false,
  complete:rallies.length>0&&rallies.every(p=>p.credited)&&estimatedScore.games[0]+estimatedScore.games[1]===1};
}
module.exports={estimateRigGame,disconnected};
if(require.main===module){
 const fs=require('node:fs');
 const [file,team,output,mode]=process.argv.slice(2);
 const result=estimateRigGame(JSON.parse(fs.readFileSync(file)),{nearTeam:Number(team),allowLowConfidence:mode!=='--defer-low'});
 fs.writeFileSync(output,JSON.stringify(result,null,2)+'\n');
 console.log(result.rallies.map(p=>[p.start,p.t,p.readyAt,p.winnerSide,p.credited,p.displayPoints,p.games]));
}
