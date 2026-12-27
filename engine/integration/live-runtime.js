'use strict';
// V1 streaming integration. All graph outputs are advisory. A separate
// verified-event producer is required; this module never manufactures proof.
const {performance}=globalThis;
const {createPointEnding}=require('./point-ending');
const {createNetMotionProposal}=require('../vision/net-motion-proposal');
const {createTerminalBounceCues}=require('../vision/terminal-bounce-cues');
const {createMixedBounceCues}=require('../vision/mixed-bounce-fit');
const {createOrdinaryJournal}=require('./ordinary-journal');
const {createAutomaticScoreFlow}=require('./automatic-score-flow');
const {createEstimatedScoreboard}=require('./basic-scoreboard');
const {createContinuousMHT}=require('../vision/neural-physical-mht');
const {createRecoveryLane}=require('./recovery-lane');
const {camerasForMount,profile}=require('../vision/observability');
const {collect,reconstruct}=require('../vision/event-history');
const {optimize}=require('../vision/rally-global');
const {createRallySegmentation}=require('./rally-segmentation');
const {createEventTimeline,replayMatchTimeline}=require('./match-intelligence');
const {verifyServiceFacts}=require('./contact-verification');
const {verifyTerminal}=require('./terminal-verification');
const {createLiveServeCues}=require('./live-serve-cues');
const {createLiveRacketAudit}=require('../vision/live-racket-contact');
const {createPoseSwing}=require('../vision/pose-swing');
const {evaluate:assessServiceMotion}=require('../rally/service-motion-geometry');
const copy=x=>JSON.parse(JSON.stringify(x));
function createLiveRuntime({mountSide=1,mountGap=.015,mountDepth=.06,lag=.5,graphPeriod=.25,windowSeconds=1.0,graphPaths=3,matchConfig={},basicScoreConfig={},mhtOptions={},estimatedScoreConfig=null,endingMode='proposal',automaticScore=false,monoNetDrop=false,doubleBounceScore=false,mixedBounceScore=false,robustBounce=false,netMotionProposal=false,userGameStartRequired=false,playerMaxGap=.65,integratedRecovery=false,extendedRecovery=true,onTrace=null}={}){
 if(![-1,1].includes(mountSide)||!(lag>=.2&&lag<=.5)||!(graphPeriod>=.1&&graphPeriod<=1)||!(windowSeconds>=lag&&windowSeconds<=2)||!Number.isInteger(graphPaths)||graphPaths<1||graphPaths>4)throw Error('invalid live limits');
 const rig=camerasForMount(mountSide,mountGap,mountDepth),cameras=rig.map(c=>({id:c.id,s:c.side,position:c.o,forward:c.f,right:c.r}));
 // Replays must use the original roster and rules, even when the caller
 // subsequently reuses its configuration objects for a different game.
 matchConfig=copy(matchConfig);
 estimatedScoreConfig=estimatedScoreConfig&&{...estimatedScoreConfig};
 const basic=createOrdinaryJournal(basicScoreConfig);
 const floorFit=robustBounce&&doubleBounceScore?require('../vision/measured-floor').createMeasuredFloor({recoverGaps:integratedRecovery}):null;
 const netMotion=netMotionProposal?createNetMotionProposal():null;
 if(userGameStartRequired&&(!automaticScore||!estimatedScoreConfig||estimatedScoreConfig.started===true))throw Error('START mode requires an unstarted estimated score configuration');
 let estimates=estimatedScoreConfig?createEstimatedScoreboard(estimatedScoreConfig):null,gameStart=null,gameActive=!userGameStartRequired;
 const newTracker=()=>createContinuousMHT({...mhtOptions,mountSide,mountGap,mountDepth,lag,retainStereoSeeds:true,courtTopology:true,rapidSurfaceTransitions:true});
 const rigOptions={mountSide,mountGap,mountDepth};
 const newRecovery=()=>integratedRecovery?createRecoveryLane({lag,extendedRecovery,...rigOptions}):null;
 let tracker=newTracker(),recovery=newRecovery();
 if(onTrace!==null&&typeof onTrace!=='function')throw Error('invalid trace sink');
 const pipeline={frames:0,clockAccepted:0,mhtAdmissible:0,mhtRejected:0,stereoPairs:0,mhtBranches:0,neuralCues:0,embeddingCues:0,selectedFrames:0,playerFrames:0,racketFrames:0,poseFrames:0,serveCues:0,endingCues:0,bounceCues:0,netMotionCues:0,rallyStarts:0,estimates:0,reviews:0,routeReasons:{},trackingStatuses:{}};
 const tally=(o,k)=>o[k]=(o[k]??0)+1;
 const autoFlow=automaticScore?createAutomaticScoreFlow({monoNetDrop,doubleBounceScore}):null;
 const segmentation=createRallySegmentation({playerMaxGap,checkDepartureUncertainty:!!floorFit}),verified=createEventTimeline(),serveCues=createLiveServeCues({rig:integratedRecovery?rigOptions:null}),racketAudit=createLiveRacketAudit(),poseSwing=createPoseSwing(),pointEnding=createPointEnding({mode:endingMode}),terminalBounce=createTerminalBounceCues(),mixedBounce=mixedBounceScore?createMixedBounceCues():null;
 let last=-Infinity,watermark=-Infinity,lastGraph=-Infinity,ring=[],graph=null,staleReason=null,official=null,graphLog=[],segmentsSeen=0;
 const metrics={frames:0,lateRays:0,receivedRays:0,selected:0,monoSelected:0,graphUpdates:0,graphAccepted:0,graphAmbiguous:0,graphNoSupport:0,revisionCount:0,graphCorrections:0,peakRing:0,peakPathEntries:0,overflows:0};
 const timing={frames:[],graph:[]},hist=new Map();
 function solveWindow(result,t,asOf){
  lastGraph=t;metrics.graphUpdates++;
  const then=performance.now(),byTime=new Map(ring.map(f=>[f.t,f]));
  const alternatives=[],seen=new Set(),distinct=new Set((result.paths??[]).map(p=>p.path.map(q=>q.ids.join(',')).join('/')));
  for(const p of result.paths??[]){
   const key=p.path.map(q=>q.ids.join(',')).join('/');
   if(seen.has(key))continue;seen.add(key);
   const rows=p.path.flatMap(q=>{
    const f=byTime.get(q.t);if(!f||!q.ids.length)return [];
    const rays=f.candidates.filter(r=>q.ids.includes(r.observationId));
    if(rays.length!==q.ids.length||new Set(rays.map(r=>r.camera)).size!==rays.length)return [];
    return [{t:f.t,readyAt:f.readyAt,rayEvidence:rays}];
   });
   if(rows.length<6)continue;
   const playerContext=[...new Map(ring.flatMap(f=>f.players?.players?.map(p=>({t:f.players.t,readyAt:f.players.readyAt,xyz:[...p.xy,0],side:p.side,playerId:p.id??p.trackletId,observed:true,sigma:.2,sideCoverageComplete:false}))??[]).map(q=>[q.t+'/'+q.playerId+'/'+q.xyz.join(','),q])).values()];
   const racketContext=ring.flatMap(f=>f.rackets??[]);
   const candidates=collect({rows,racketContext,...(recovery?.graphContext(rows,asOf)??{})});
   const history=reconstruct(candidates,{asOf,offline:true,beam:8,maxGroups:30});
   const fit=optimize({history,rows,cameras,calibration:profile,playerContext,racketContext},{asOf,mountSide,mountGap,mountDepth,maxDuration:2,maxKnots:6,maxSamples:400,maxHistories:8});
   alternatives.push({trackId:p.trackId,rank:p.rank,status:fit.status,fit});
   if(alternatives.length>=graphPaths)break;
  }
  const accepted=alternatives.filter(q=>['conditional_fit','ambiguous'].includes(q.status));
  // Do not compare absolute costs across different observation associations.
  // Distinct accepted association paths remain separate hypotheses.
  const budgetLimited=distinct.size>seen.size;
  const status=!accepted.length?'insufficient_or_rejected':budgetLimited||accepted.length>1||accepted.some(q=>q.status==='ambiguous')?'ambiguous':'conditional_fit';
  if(accepted.length)metrics.graphAccepted++;else metrics.graphNoSupport++;
  if(status==='ambiguous')metrics.graphAmbiguous++;
  let revisions=0;
  if(accepted.length===1&&status==='conditional_fit'){
   const h=accepted[0].fit.hypotheses[0];
   for(const p of h.trajectory){
    if(t-p.t>lag+1e-8||p.t>t||asOf-p.t>lag+1e-8)continue;
    const k=p.t.toFixed(8),old=hist.get(k);
    if(old&&Math.hypot(...old.xyz.map((x,j)=>x-p.xyz[j]))>.02)revisions++;
    hist.set(k,{...p,readyAt:asOf,observed:false,confirmed:false,scoreEligible:false});
   }
  }
  for(const [k,p] of hist)if(t-p.t>lag)hist.delete(k);
  metrics.graphCorrections+=revisions;
  timing.graph.push(performance.now()-then);
  graph={t,readyAt:asOf,status,budgetLimited,paths:alternatives.length,accepted:accepted.length,revisions,alternatives:alternatives.map(q=>({trackId:q.trackId,status:q.status,samples:q.fit.samples??0,plausibleOutcomes:q.fit.plausibleOutcomes??[],events:q.fit.hypotheses?.[0]?.events??[]})),scoreEligible:false};
  graphLog.push(graph);
 }
 function push(f){
  const begin=performance.now();
  if(!Number.isFinite(f.t)||f.t<=last||!Number.isFinite(f.readyAt)||f.readyAt<f.t||f.readyAt<watermark||!Array.isArray(f.candidates))throw Error('invalid live frame clock');
  // Reject an unavailable external observation before consuming the frame.
  // A retry with the correct clock must see exactly the same tracker state.
  if(f.estimate){
   const e=f.estimate;
   if(!estimates||!Number.isFinite(e.readyAt)||e.readyAt>f.readyAt||!Number.isFinite(e.t)||
      e.t<0||e.t>f.t||e.t>e.readyAt)throw Error('disabled or unavailable estimate');
   // A delayed delivery can carry an old estimate or an old gap across
   // START. Check acquisition time before advancing either clock. Retain
   // in-game late repairs, including decisions delivered after a later point.
   if(gameStart&&f.t>=gameStart.t&&f.readyAt>=gameStart.readyAt&&e.t<gameStart.t)
    throw Error('estimate before game start');
  }
  // Caller advances a monotonic availability watermark. Never process
  // a late historical observation at its original acquisition time.
  last=f.t;watermark=f.readyAt;metrics.frames++;
  metrics.receivedRays+=f.candidates.length;
  const candidates=f.candidates.filter(r=>!r.interpolated&&!r.predicted&&r.observed!==false&&Number.isFinite(r.readyAt)&&r.readyAt>=f.t&&r.readyAt<=watermark&&r.readyAt-f.t<=lag+1e-8&&watermark-f.t<=lag+1e-8);
  metrics.lateRays+=f.candidates.length-candidates.length;
  const startTime=gameStart?.t??-Infinity;
  const players=f.players&&Number.isFinite(f.players.readyAt)&&f.players.readyAt<=watermark&&f.players.t>=startTime&&f.players.t<=f.t?f.players:null;
  const rackets=(f.rackets??[]).filter(r=>r.observed===true&&r.readyAt<=watermark&&r.readyAt>=r.t&&r.t>=startTime&&r.t<=f.t);
  const frame={t:f.t,readyAt:watermark,candidates,players,rackets};
  if(userGameStartRequired&&!gameActive){
   if(gameStart&&f.t>=gameStart.t&&watermark>=gameStart.readyAt){
    gameActive=true;tracker=newTracker();recovery=newRecovery();ring=[];hist.clear();graph=null;lastGraph=-Infinity;
   }else{
    // Do not feed pre-START observations into stateful scoring modules.
    // They cannot leave an unresolved episode in the new match.
    timing.frames.push(performance.now()-begin);
    return {t:f.t,readyAt:watermark,tracking:'await_user_start',graph:null,boundaries:[],decisions:[],autoEstimate:null,scoreEligible:false};
   }
  }
  if(!staleReason)estimates?.observePlayers(players,f.t,watermark);
  ring.push(frame);while(ring.length&&ring[0].t<f.t-windowSeconds-1e-8)ring.shift();
  const r=tracker.push([frame]),q=r.rows[0];
  const priorAttempt=segmentation.attemptId();
  metrics.selected+=+!!q.selected;metrics.monoSelected+=+(q.selected?.observationIds.length===1);metrics.revisionCount+=r.revisions.filter(x=>x.readyAt-x.t<=lag+1e-8).length;
  metrics.overflows+=r.diagnostics.overflows;metrics.peakRing=Math.max(metrics.peakRing,ring.length);metrics.peakPathEntries=Math.max(metrics.peakPathEntries,r.retainedPathEntries);
  const recovered=recovery?.push(frame,q,{discarded:f.candidates.length!==candidates.length})??null;
  const evidenceFrame=recovered?{...frame,candidates:recovered.rays,flightBridge:recovered.bridge}:frame;
  const netMotionCue=netMotion?.push(evidenceFrame)??null;
  const endingCue=pointEnding.push(evidenceFrame),stereoBounceCue=terminalBounce.push(evidenceFrame),mixedBounceCue=mixedBounce?.push(evidenceFrame)??null;
  const measuredFloorCue=floorFit?.push(evidenceFrame)??null;
  // Feed all frames into each detector, consume at most one candidate.
  // Simultaneous estimates that disagree are never resolved by priority.
  const primary=stereoBounceCue??mixedBounceCue;
  const conflict=primary&&measuredFloorCue&&(primary.conditionalWinnerSide!==measuredFloorCue.conditionalWinnerSide||
    Math.abs(primary.t-measuredFloorCue.t)>.08);
  const bounceCue=conflict?null:(primary??measuredFloorCue);
  const serveCue=serveCues.push(evidenceFrame),racketCue=racketAudit.push(evidenceFrame),swingCues=poseSwing.push({t:f.t,readyAt:watermark,samples:(f.poseSamples??[]).filter(p=>rig.some(c=>c.id===p.camera))});
  const boundaries=segmentation.push({...evidenceFrame,selected:q.selected,handoff:recovered?.track.handoff,occlusion:recovered?.track.occlusion,serveCue,racketCue,swingCues,endingCue,bounceCue,recoveryCue:recovered?.continuation??null});
  // Evidence producers and the unverified video estimator have distinct input contracts.
  // An ending proposal is insufficient even to declare a gap in the point journal.
  const decisions=[];
  const autoEstimate=autoFlow?.push({...evidenceFrame,bounceCue,recoveryCue:recovered?.continuation??null},boundaries)??null;
  if(autoEstimate&&autoEstimate.kind!=='review'){
   const linked=segmentation.acceptOutcome(autoEstimate);
   if(linked)boundaries.push(linked);
  }
  if(!staleReason){
   for(const evidence of f.ordinaryEvidence??[]){
    if(['match_start','side_map'].includes(evidence.kind))basic.submit(evidence,watermark);
    else if(evidence.kind==='unresolved_point')basic.markGap(evidence,watermark);
    else decisions.push(submitOrdinaryOutcome(evidence));
   }
   if(autoEstimate&&estimates){
    if(autoEstimate.kind==='review')estimates.markGap({id:'auto:'+autoEstimate.attemptId,ballId:'auto-ball:'+autoEstimate.attemptId,t:autoEstimate.t,readyAt:autoEstimate.readyAt,reason:autoEstimate.reason});
    else estimates.submitEstimate(autoEstimate);
   }
   if(f.estimate){
    const e=f.estimate;
    if(e.kind==='unresolved_point'||e.kind==='coverage_gap')estimates.markGap(e);
    else estimates.submitEstimate(e);
   }
  }
  if(f.t-lastGraph>=graphPeriod-1e-8)solveWindow(r,f.t,watermark);
  pipeline.frames++;pipeline.clockAccepted+=candidates.length;pipeline.mhtAdmissible+=r.diagnostics.available??0;pipeline.mhtRejected+=candidates.length-(r.diagnostics.available??0);pipeline.stereoPairs+=r.diagnostics.stereoPairs??0;pipeline.mhtBranches+=r.diagnostics.branches??0;pipeline.neuralCues+=r.diagnostics.neuralCues??0;pipeline.embeddingCues+=r.diagnostics.embeddingCues??0;pipeline.selectedFrames+=+!!q.selected;pipeline.playerFrames+=+!!players;pipeline.racketFrames+=+(rackets.length>0);pipeline.poseFrames+=+!!f.poseSamples?.length;pipeline.serveCues+=+!!serveCue;pipeline.endingCues+=+!!endingCue;pipeline.bounceCues+=+!!bounceCue;pipeline.netMotionCues+=+!!netMotionCue;pipeline.rallyStarts+=boundaries.filter(e=>e.kind==='rally_start_candidate').length;pipeline.estimates+=+(!!autoEstimate&&autoEstimate.kind!=='review');pipeline.reviews+=+(autoEstimate?.kind==='review');tally(pipeline.routeReasons,recovered?.reason??'legacy_raw');tally(pipeline.trackingStatuses,q.status);
  if(onTrace)onTrace({t:f.t,readyAt:watermark,inputRays:f.candidates.length,clockAccepted:candidates.length,mhtAdmissible:r.diagnostics.available??0,stereoPairs:r.diagnostics.stereoPairs??0,tracking:q.status,selectedIds:q.selected?.observationIds??[],routedRays:evidenceFrame.candidates.length,route:recovered?.reason??'legacy_raw',recovery:recovered?.summary??null,players:players?.players?.length??0,rackets:rackets.length,poseSamples:f.poseSamples?.length??0,cues:{serve:serveCue?.kind??null,racket:racketCue?.status??null,ending:endingCue?.status??null,bounce:bounceCue?.kind??null,net:netMotionCue?.kind??null},boundaries:boundaries.map(e=>e.kind),decision:autoEstimate?.kind??null,reason:autoEstimate?.reason??null});
  timing.frames.push(performance.now()-begin);
  return {t:f.t,readyAt:watermark,tracking:q.status,ballTrack:recovered?{...recovered.track,attemptId:segmentation.attemptId()??priorAttempt}:null,graph:graph?.status??null,serveCue,racketCue,swingCues,endingCue,bounceCue,netMotionCue,boundaries,decisions,autoEstimate,scoreEligible:decisions.some(d=>d.applied)};
 }
 // Explicit verified-input boundary, separate from the vision path.
 // Only evidence available by the live watermark can enter the journal.
 function submitVerified(e){
  if(staleReason)throw Error('score frozen: coverage requires review');
  if(e?.confirmed!==true||e.source!=='independent_verified_sensor'||!Array.isArray(e.proof)||!e.proof.length||e.proof.some(p=>typeof p!=='string'||!p)||!Number.isFinite(e.readyAt)||e.readyAt>watermark)throw Error('unavailable or unverified referee input');
  verified.append(e);official=replayMatchTimeline(verified.snapshot().events,matchConfig);
  return display();
 }
 function submitServiceFacts(input){
  const q=verifyServiceFacts(input);
  if(q.event&&q.event.readyAt<=watermark)submitVerified(q.event);
  else if(q.event)return {status:'review',reason:'unavailable_service_evidence'};
  return q;
 }
 function submitRallyClosure(input){
  const q=verifyTerminal({...input,asOf:watermark});
  if(q.event)submitVerified(q.event);
  return q;
 }
 // Deliberate user setup event. Not independent_verified_sensor.
 function startGame({id,t,readyAt,firstServerSide,nearTeam=firstServerSide===-1?0:1}={}){
  if(!userGameStartRequired||gameStart||staleReason||typeof id!=='string'||!id||!Number.isFinite(t)||t<0||t<last||
     !Number.isFinite(readyAt)||readyAt<t||readyAt<watermark||![-1,1].includes(firstServerSide)||![0,1].includes(nearTeam))throw Error('invalid START command');
  gameStart={id,t,readyAt,firstServerSide,nearTeam,source:'user_game_setup',confirmed:false,scoreEligible:false};
  estimates=createEstimatedScoreboard({...estimatedScoreConfig,started:true,nearTeam});
  return display();
 }
 function submitEstimatedSideMap(e){
  if(!estimates||staleReason||userGameStartRequired&&!gameActive||!Number.isFinite(e?.readyAt)||e.readyAt>watermark||!Number.isFinite(e.t)||e.t>last||e.t<(gameStart?.t??0))
   throw Error('unavailable estimated side map');
  const board=estimates.snapshot(),prior=board.pointResults.at(-1);
  // A change of ends clears nearTeam. Keep the identity implied by
  // the last credited physical side until the opposite map is observed.
  // Let the journal handle retries and conflicting IDs as before.
  if(board.status==='await_side_map'&&prior&&!estimates.journal().some(row=>row.id===e.id)){
   const previousNear=prior.winnerSide===-1?prior.team:1-prior.team;
   if(e.t<=prior.t||e.nearTeam!==1-previousNear)throw Error('unexpected estimated side change');
  }
  return estimates.submitSideMap(e);
 }
 function submitOrdinaryOutcome(input){
  if(staleReason)return {status:'review',reason:'coverage_requires_review',scoreEligible:false};
  return basic.submitOutcome(input,watermark);
 }
 function submitOrdinaryStart(e){
  if(e?.kind!=='match_start'||staleReason)throw Error('invalid start or frozen score');
  return basic.submit(e,watermark);
 }
 function submitOrdinarySideMap(e){
  if(!Number.isFinite(e?.readyAt)||e.readyAt>watermark||e.kind!=='side_map')throw Error('unavailable side map');
  return basic.submit(e,watermark);
 }
 function markOrdinaryGap(e){return e?basic.markGap(e,watermark):basic.freeze('unresolved_score_continuity');}
 function connectionLost(){staleReason='connection_lost';basic.freeze('connection_lost');estimates?.freeze('connection_lost');return display();}
 function connectionRestored(){if(staleReason==='connection_lost')staleReason='coverage_requires_review';return display();}
 function display(){
  const s=official?.lastKnownState??null,reason=official?.reason;
  const blocked=!!staleReason||!!reason&&!['missing_verified_match_end','unresolved_rally'].includes(reason);
  const status=staleReason??(!s?'await_verified_start':blocked?'review':official.complete?'finished':s.phase);
  const p=s?.points;
  const format=(i)=>s.tiebreak?String(p[i]):p[0]>=3&&p[1]>=3?(p[i]>p[1-i]?'AD':'40'):String([0,15,30,40][Math.min(3,p[i])]);
  return {status,stale:blocked,gameStart:gameStart?copy(gameStart):null,gameActive,points:s?[format(0),format(1)]:null,games:s?.games.slice()??null,sets:s?.sets.slice()??null,server:s?.server??null,attempt:s?.attempt??null,pointId:s?.pointId??null,lastDecision:copy(official?.points.at(-1)??null),autonomousScoreCertified:false,ordinaryScore:basic.snapshot(),estimatedScore:estimates?.snapshot()??null};
 }
 function report(){
  const seg=segmentation.report(),stats=a=>{const x=a.slice().sort((a,b)=>a-b);return {count:x.length,p50:x[Math.floor(.5*(x.length-1))]??null,p95:x[Math.floor(.95*(x.length-1))]??null,p99:x[Math.floor(.99*(x.length-1))]??null,max:x.at(-1)??null,total:x.reduce((s,v)=>s+v,0)};};
  return {metrics:{...metrics},pipeline:{...pipeline,recovery:recovery?.report()??null},timingMs:{push:stats(timing.frames),graph:stats(timing.graph)},segmentation:seg,serveCues:serveCues.report(),racketAudit:racketAudit.report(),poseSwing:poseSwing.report(),pointEnding:pointEnding.report(),netMotion:netMotion?.report()??null,terminalBounce:terminalBounce.report(),measuredFloor:floorFit?.report()??null,mixedBounce:mixedBounce?.report()??null,automaticScore:autoFlow?.report()??null,graphLog:copy(graphLog),display:display(),verifiedPoints:official?.points.length??0,officialScore:official?.score??null,scoreEligible:false};
 }
 return {push,startGame,submitEstimatedSideMap,submitVerified,submitServiceFacts,submitRallyClosure,submitOrdinaryOutcome,submitOrdinaryStart,submitOrdinarySideMap,markOrdinaryGap,ordinaryJournal:basic.journal,estimatedJournal:()=>estimates?.journal()??[],assessServiceMotion,display,connectionLost,connectionRestored,report};
}
module.exports={createLiveRuntime};
