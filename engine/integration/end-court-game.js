'use strict';
// A single game with a known initial side map and 0:0 points. Use a fresh
// runtime per session. External camera estimates never assert sensor facts.
const {createLiveRuntime}=require('./live-runtime');
const {analyzeEndCourt}=require('../vision/end-court');

// Replay with immutable decisions. The extractor uses two future frames
// for differencing, so hide two full samples at every prefix boundary.
// The audio detector also gets its own prefix, including its noise floor.
function progressiveRallies(data){
 const {audioPrefixes,rows,rear,start,end}=data;
 if(!Array.isArray(audioPrefixes)||audioPrefixes.at(-1)?.[0]!==end||rows.length!==rear.length)
  throw Error('missing replay window');
 const closed=[];
 let last=start,n=0;
 for(const [asOf,audio] of audioPrefixes){
  if(!(asOf>last&&asOf<=end)||audio.some(([t])=>!(t>=start&&t<asOf)))throw Error('invalid prefix clock');
  last=asOf;
  while(n<rows.length&&rows[n][0]<asOf)n++;
  if(n<3)continue;
  const prefix={schema:data.schema,preset:data.preset,featureWidth:data.featureWidth,
   midX:data.midX,netY:data.netY,mask:data.mask,start,end:asOf,
   rows:rows.slice(0,n-2),rear:rear.slice(0,n-2),audio};
  const pending=analyzeEndCourt(prefix);
  for(const [i,r] of pending.entries()){
   if(closed.length&&r.start<=closed.at(-1).start+1)continue;
   // An open serve is not a gap. Wait for a decision, the next serve,
   // or the end of the capture. Never revise an earlier prediction.
   if(r.winnerSide!==null||i+1<pending.length||asOf===end)closed.push(r);
  }
 }
 return closed;
}

function estimateGame(data,{nearTeam,sessionId='end-camera',allowLowConfidence=true}={}){
 if(![0,1].includes(nearTeam)||typeof sessionId!=='string'||!sessionId.trim())throw Error('missing game setup');
 const progressive=data.audioPrefixes!==undefined;
 const candidates=progressive?progressiveRallies(data):analyzeEndCourt(data);
 const runtime=createLiveRuntime({estimatedScoreConfig:{started:true,nearTeam}});
 const rallies=candidates.map((q,i)=>{
  const ballId=sessionId+'/rally/'+(i+1),id=ballId+'/point',attemptId=ballId+'/serve';
  const base={id,ballId,t:q.t??q.start,readyAt:q.readyAt,reason:q.reason};
  const uncertain=q.winnerSide==null||(!allowLowConfidence&&q.confidence==='low');
  const estimate=uncertain?{...base,kind:'unresolved_point'}:
    {...base,winnerSide:q.winnerSide,proof:[attemptId,q.reason,JSON.stringify(q.evidence)],
     confirmed:false,scoreEligible:false,estimated:true};
  const before=runtime.display().estimatedScore;
  runtime.push({t:base.t,readyAt:base.readyAt,candidates:[],estimate});
  const board=runtime.display().estimatedScore;
  const credited=board.pointCount===before.pointCount+1&&board.pointResults.at(-1)?.id===id;
  return {...q,id,attemptId,ballId,credited,reviewSuggested:uncertain||q.confidence==='low',
   displayPoints:board.displayPoints,games:board.games,status:board.status};
 });
 const {estimatedScore,ordinaryScore,points}=runtime.display();
 return {schema:'end-court-game-v1',mode:progressive?'prefix_replay':'offline_estimated',preset:data.preset,mask:data.mask,
  sessionId,start:data.start,end:data.end,nearTeam,allowLowConfidence,frames:data.rows.length,
  rallies,estimatedScore,ordinaryPointCount:ordinaryScore.pointCount,officialPoints:points,
  confirmed:false,scoreEligible:false,complete:rallies.length>0&&rallies.every(r=>r.credited)&&
   estimatedScore.games[0]+estimatedScore.games[1]===1};
}
module.exports={estimateGame};
