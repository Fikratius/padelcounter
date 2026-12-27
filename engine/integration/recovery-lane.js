'use strict';
// Integrate existing physical estimators on measured rays. Never promote a
// model-assisted position to a measurement or terminal fact.
const {createIMMFlightTracker}=require('../vision/imm-flight');
const {createMonoFlightSupport}=require('../vision/mono-flight-support');
const {smoothFixedLag}=require('../vision/fixed-lag');
const {valid}=require('../vision/ray-flight');
const {recoverArc}=require('../vision/ray-handoff');
const {camerasForMount}=require('../vision/observability');
const {createNetBridgeAudit}=require('../vision/net-blind-zone-bridge');
function route(frame,selected){
 const raw=frame.candidates;
 // Keep all competing hypotheses when sides conflict or MHT is ambiguous.
 // Only route an actually selected, same-side measured association.
 if(raw.length<=2)return {rays:raw,reason:'raw_unique_or_missing'};
 if(!selected?.observed||!Array.isArray(selected.observationIds)||!selected.observationIds.length||new Set(raw.map(r=>r.side)).size!==1)return {rays:raw,reason:'competing_preserved'};
 const ids=new Set(selected.observationIds),rs=raw.filter(r=>ids.has(r.observationId));
 if(rs.length!==ids.size||rs.length>2||new Set(rs.map(r=>r.camera)).size!==rs.length||rs.some(r=>!valid(r)||r.predicted||r.provenance!=='input_ray'))return {rays:raw,reason:'competing_preserved'};
 return {rays:rs,reason:'mht_measured_association'};
}
// Only a short loss bracketed by the same measured MHT track may
// reconnect the two arcs. Predictions never enter the raw ray array.
function recoveredFlight(window,fit){
 const missing=window.slice(4,-4),left=window[3],right=window.at(-4);
 if(!missing.length||missing.some(r=>r.rayEvidence.length)||right.t-left.t>.12+1e-8||
    window.some(r=>r.blocked)||left.id==null||window.some(r=>r.id!==left.id||r.impactAt>=left.t)||
    fit.windows.length!==1||fit.windows[0].model!=='flight'||fit.contacts.length||
    fit.positions.length!==missing.length)return null;
 const side=left.rayEvidence[0].side;
 if(fit.positions.some((p,i)=>p.t!==missing[i].t||p.sigma>.15||p.xyz[2]<=.10||
    (p.xyz[1]-10)*side<=.10||Math.hypot(...p.xyz.map((x,j)=>x-missing[i].forecast[j]))>.15))return null;
 return {from:left.t,to:right.t,trackId:left.id,side,readyAt:window.at(-1).readyAt,
  positions:fit.positions,observationIds:window.flatMap(r=>r.rayEvidence.map(q=>q.observationId)),
  observed:false,confirmed:false,identityCertified:false,scoreEligible:false};
}
function createRecoveryLane({lag=.5,extendedRecovery=true,...rig}={}){
 const cameras=new Map(camerasForMount(rig.mountSide,rig.mountGap,rig.mountDepth).map(c=>[c.id,c]));
 const gapReasons={};
 let flank=[],pending=null,lastCrossing=-Infinity;
 // Keep only the latest uninterrupted measured run and one unresolved gap.
 // A competing candidate or a late packet interrupts both sides of the fit.
 function extend(f,rs,blocked,trackId){
  const validInput=rs.every(r=>{
   const c=cameras.get(r.camera);
   return c&&r.side===c.side&&r.observationId&&r.readyAt>=f.t&&r.readyAt<=f.readyAt&&
    !r.interpolated&&r.observed!==false&&r.origin.every((x,j)=>Math.abs(x-c.o[j])<1e-6);
  });
  if(blocked||!validInput){flank=[];pending=null;return null;}
  if(!rs.length)return null;
  const prev=flank.at(-1),side=rs[0].side;
  if(prev&&(prev.rs[0].side!==side||f.t-prev.t>.061)){
   const gap=f.t-prev.t;
   const across=prev.rs[0].side!==side;
   pending=flank.length>=5&&gap>(across ? .04 : .12)+1e-8&&gap<=(across ? .8 : .5)+1e-8
    ?{pre:flank,across,from:prev.t,to:f.t,waitUntil:f.t}:null;
   flank=[];
  }
  flank.push({t:f.t,rs,trackId});
  while(flank.length&&f.t-flank[0].t>.2+1e-8)flank.shift();
  if(!pending)return null;
  if(f.t-pending.to>.2+1e-8||pending.across&&lastCrossing>=pending.from){pending=null;return null;}
  if(flank.length<5||f.t-pending.to<.08-1e-8||f.t<pending.waitUntil-1e-8)return null;
  const {pre,from,to}=pending;
  const ticks=history.filter(p=>p.t>from&&p.t<to).map(p=>p.t);
  if(!ticks.length){pending=null;return null;}
  // Use one additional, longer support window if the first lacks depth.
  const result=recoverArc(pre,flank,ticks,f.readyAt);
  gapReasons[result.status]=(gapReasons[result.status]??0)+1;
  if(!result.positions){
   if(pending.retried||!['weak_depth','insufficient_ray_support','uncertain_crossing_geometry','uncertain_surface'].includes(result.status))pending=null;
   else {pending.retried=true;pending.waitUntil=f.t+.06;}
   return null;
  }
  pending=null;
  return {...result,fromTrackId:pre.at(-1).trackId,toTrackId:trackId};
 }
 const net=createNetBridgeAudit({...rig,retainEvents:false});
 const shadow=typeof process!=='undefined'&&process.env?.SWOOSH_FULL_OCCLUSION_SHADOW==='1';
 let lastConflict=-Infinity;
 const imm=createIMMFlightTracker({temporal:true,depthMixture:true});
 const mono=createMonoFlightSupport();
 const counts={frames:0,usableFrames:0,immHypothesisFrames:0,immMonoFrames:0,immAmbiguousFrames:0,immEventFrames:0,monoFits:0,fixedLagAttempts:0,fixedLagPositions:0,fixedLagContacts:0,continuations:0,conflicts:0,graphTrajectoryInputs:0,graphFixedLagInputs:0,bearingHandoffs:0,sameSideGaps:0,recoveredTicks:0,coastFrames:0,flightBridges:0,bridgedFrames:0};
 const fixedReasons={};
 let history=[],fixedHistory=[];
 function push(f,q,{discarded=false}={}){
  counts.frames++;
  const routed=route(f,q.selected);
  // No ambiguous multi-pair set is force-fed into the single-association IMM.
  const rs=routed.rays.length<=2&&new Set(routed.rays.map(r=>r.camera)).size===routed.rays.length&&new Set(routed.rays.map(r=>r.side)).size<=1&&routed.rays.every(r=>valid(r)&&r.provenance==='input_ray'&&!r.predicted)?routed.rays:[];
  counts.usableFrames+=+!!rs.length;
  const racketContext=f.rackets?.find(p=>p.observed===true&&p.readyAt<=f.readyAt&&
    p.t<=f.t&&f.t-p.t<=.025);
  const x=imm.step({t:f.t,rayEvidence:rs,racketContext});
  counts.immHypothesisFrames+=+!!x.hypotheses.length;counts.immMonoFrames+=+(x.status==='mono'||x.status==='weak_stereo'||x.status==='temporal');counts.immAmbiguousFrames+=+(x.status==='ambiguous');counts.immEventFrames+=+!!x.eventHypothesis;
  const m=mono.push({...f,candidates:rs});counts.monoFits+=+!!m;
  const coast=q.status==='coast'&&!f.candidates.length&&!discarded?q.alternatives[0]:null;
  const state=q.selected??coast;
  const agrees=state&&state.sigma<=.35&&state.observationIds.length===rs.length&&
    rs.every(r=>state.observationIds.includes(r.observationId));
  // Multiple possible depths for a unique bearing are resolved by the
  // two flanks. Competing measurements still invalidate the whole fit.
  const rawConflict=discarded||rs.length!==f.candidates.length||!!f.rackets?.length;
  const blocked=rawConflict||q.status==='ambiguous'||x.status==='ambiguous';
  if(blocked)lastConflict=f.t;
  const crossing=net.push({...f,candidates:rs},extendedRecovery?history:[]);
  let handoff=crossing?.status==='conditional_clear_crossing'&&
    f.readyAt-crossing.t<=lag&&crossing.t-crossing.gapSeconds>lastConflict?crossing:null;
  if(extendedRecovery&&handoff&&handoff.t-handoff.gapSeconds<=lastCrossing)handoff=null;
  if(handoff)lastCrossing=handoff.t;
  const delayed=extendedRecovery?extend(f,rs,rawConflict,state?.trackId??null):null;
  const occlusion=delayed?.status==='conditional_same_side_flight'?delayed:null;
  if(delayed?.status==='conditional_clear_crossing'){
   handoff=delayed;
   lastCrossing=handoff.t;
   counts.bearingHandoffs++;
  }
  if(occlusion)counts.sameSideGaps++;
  counts.recoveredTicks+=(occlusion??handoff)?.positions?.length??0;
  if(handoff)counts.handoffs=(counts.handoffs??0)+1;
  if(coast&&agrees)counts.coastFrames++;
  history.push({t:f.t,readyAt:f.readyAt,rayEvidence:rs,imm:x,blocked,
    id:agrees?state.trackId:null,forecast:coast?.xyz,
    impactAt:Math.max(state?.event?.t??-Infinity,x.eventHypothesis?.t??-Infinity)});
  history=history.filter(r=>f.t-r.t<=(extendedRecovery?Math.max(1.05,lag+.12):lag+.12));
  let fixed=null,bridge=null;
  // Four stereo frames per end supply the solver's minimum of 16 rays
  // even when all cameras lost sight of the ball. Fit this gap only once.
  if(history.length>=9&&history.slice(-4).every(r=>r.rayEvidence.length===2)&&history.at(-5).rayEvidence.length!==2){
   let i=history.length-5;
   while(i>=0&&history[i].rayEvidence.length!==2)i--;
   const window=history.slice(Math.max(0,i-3)),gap=window.slice(4,-4);
   const empty=gap.length>0&&gap.every(r=>!r.rayEvidence.length);
   const short=empty&&window.at(-4).t-window[3].t<=.12+1e-8;
   if(i>=3&&window.slice(0,4).every(r=>r.rayEvidence.length===2)&&
      !window.some(r=>r.blocked)&&(short||!empty||shadow)){
    counts.fixedLagAttempts++;
    fixed=smoothFixedLag(window,{lag,anchorCount:4,minMono:short ? .04 : .08,
      fullOcclusionShadow:short||shadow});
    if(short){
     bridge=recoveredFlight(window,fixed);
     if(bridge){counts.flightBridges++;counts.bridgedFrames+=bridge.positions.length;}
    }
    for(const [k,v] of Object.entries(fixed.status))fixedReasons[k]=(fixedReasons[k]??0)+v;
    if(!Object.keys(fixed.status).length)fixedReasons.noEligibleWindow=(fixedReasons.noEligibleWindow??0)+1;
    counts.fixedLagPositions+=fixed.positions.length;
    counts.fixedLagContacts+=fixed.contacts.length;
    if(fixed.contacts.length)fixedHistory.push({contacts:fixed.contacts,
      support:window.map(r=>({t:r.t,ids:r.rayEvidence.map(q=>q.observationId).sort()})),readyAt:f.readyAt});
   }
  }
  fixedHistory=fixedHistory.filter(r=>f.t-r.readyAt<=lag+.12);
  let continuation=null;
  // Only current measured mono support, agreement with selected MHT (when
  // present), and a bounded non-ambiguous IMM/mono position. No new strike,
  // identity, rally start, crossing, contact or score is inferred.
  if(rs.length===1){
   const a=m?.last??(x.rayObserved&&!x.predicted&&x.status==='mono'&&x.maxSigma<=.35?x.xyz:null);
   const rival=q.selected?.xyz;
   const conflict=a&&rival&&Math.hypot(...a.map((v,j)=>v-rival[j]))>.35;
   if(conflict)counts.conflicts++;
   if(a&&!conflict&&Math.sign(a[1]-10)===rs[0].side){
    continuation={t:f.t,readyAt:f.readyAt,side:rs[0].side,observationId:rs[0].observationId,xyz:a.slice(),source:m?'mono_flight_support':'imm_depth_mixture',observed:false,confirmed:false,scoreEligible:false};counts.continuations++;
   }
  }
  const track={t:f.t,readyAt:f.readyAt,status:q.status,trackId:state?.trackId??null,
   velocity:state?.velocity?.slice()??null,
   xyz:state?.xyz?.slice()??continuation?.xyz?.slice()??null,sigma:state?.sigma??null,
   predicted:!!coast,observationIds:state?.observationIds.slice()??[],continuation,bridge,
   handoff,occlusion,contact:x.eventHypothesis?{...x.eventHypothesis,xyz:x.eventHypothesis.xyz.slice()}:null,identityCertified:false,confirmed:false,scoreEligible:false};
  return {...routed,continuation,bridge,track,summary:{imm:x.status,immHypotheses:x.hypotheses.length,monoFit:!!m,fixedLag:fixed?.status??null,continuation:continuation?.source??null}};
 }
 function graphContext(rows,asOf){
  const paths=new Map(rows.map(r=>[r.t,r.rayEvidence.map(q=>q.observationId).sort().join(',')]));
  const matches=(t,ids)=>ids.length?paths.get(t)===ids.join(','):!paths.has(t);
  const trajectory=history.filter(r=>history.at(-1).t-r.t<=lag+.12&&r.readyAt<=asOf&&r.imm.eventHypothesis&&r.imm.status!=='ambiguous'&&
    r.rayEvidence.length&&matches(r.t,r.rayEvidence.map(q=>q.observationId).sort())&&
    history.filter(q=>q.t>=r.imm.eventHypothesis.t-.15&&q.t<=r.t).every(q=>matches(q.t,q.rayEvidence.map(x=>x.observationId).sort())))
   .map(r=>({...r.imm,readyAt:r.readyAt}));
  const contacts=fixedHistory.filter(r=>r.readyAt<=asOf&&r.support.every(q=>matches(q.t,q.ids))).flatMap(r=>r.contacts);
  counts.graphTrajectoryInputs+=trajectory.length;counts.graphFixedLagInputs+=contacts.length;
  return {trajectory,fixedLag:{contacts}};
 }
 return {push,graphContext,report:()=>({...counts,gapReasons:{...gapReasons},fixedReasons:{...fixedReasons},mono:mono.report().counts,monoRejections:mono.report().rejections??{}})};
}
module.exports={route,createRecoveryLane};
