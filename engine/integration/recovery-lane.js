'use strict';
// Integrate existing physical estimators on measured rays. Never promote a
// model-assisted position to a measurement or terminal fact.
const {createIMMFlightTracker}=require('../vision/imm-flight');
const {createMonoFlightSupport}=require('../vision/mono-flight-support');
const {smoothFixedLag}=require('../vision/fixed-lag');
const {valid}=require('../vision/ray-flight');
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
function createRecoveryLane({lag=.5,...rig}={}){
 const net=createNetBridgeAudit({...rig,retainEvents:false});
 const shadow=typeof process!=='undefined'&&process.env?.SWOOSH_FULL_OCCLUSION_SHADOW==='1';
 let lastConflict=-Infinity;
 const imm=createIMMFlightTracker({temporal:true,depthMixture:true});
 const mono=createMonoFlightSupport();
 const counts={frames:0,usableFrames:0,immHypothesisFrames:0,immMonoFrames:0,immAmbiguousFrames:0,immEventFrames:0,monoFits:0,fixedLagAttempts:0,fixedLagPositions:0,fixedLagContacts:0,continuations:0,conflicts:0,graphTrajectoryInputs:0,graphFixedLagInputs:0,coastFrames:0,flightBridges:0,bridgedFrames:0};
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
  const blocked=discarded||rs.length!==f.candidates.length||q.status==='ambiguous'||
    x.status==='ambiguous'||!!f.rackets?.length;
  if(blocked)lastConflict=f.t;
  const crossing=net.push({...f,candidates:rs});
  const handoff=crossing?.status==='conditional_clear_crossing'&&
    f.readyAt-crossing.t<=lag&&crossing.t-crossing.gapSeconds>lastConflict?crossing:null;
  if(handoff)counts.handoffs=(counts.handoffs??0)+1;
  if(coast&&agrees)counts.coastFrames++;
  history.push({t:f.t,readyAt:f.readyAt,rayEvidence:rs,imm:x,blocked,
    id:agrees?state.trackId:null,forecast:coast?.xyz,
    impactAt:Math.max(state?.event?.t??-Infinity,x.eventHypothesis?.t??-Infinity)});
  history=history.filter(r=>f.t-r.t<=lag+.12);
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
   handoff,contact:x.eventHypothesis?{...x.eventHypothesis,xyz:x.eventHypothesis.xyz.slice()}:null,identityCertified:false,confirmed:false,scoreEligible:false};
  return {...routed,continuation,bridge,track,summary:{imm:x.status,immHypotheses:x.hypotheses.length,monoFit:!!m,fixedLag:fixed?.status??null,continuation:continuation?.source??null}};
 }
 function graphContext(rows,asOf){
  const paths=new Map(rows.map(r=>[r.t,r.rayEvidence.map(q=>q.observationId).sort().join(',')]));
  const matches=(t,ids)=>ids.length?paths.get(t)===ids.join(','):!paths.has(t);
  const trajectory=history.filter(r=>r.readyAt<=asOf&&r.imm.eventHypothesis&&r.imm.status!=='ambiguous'&&
    r.rayEvidence.length&&matches(r.t,r.rayEvidence.map(q=>q.observationId).sort())&&
    history.filter(q=>q.t>=r.imm.eventHypothesis.t-.15&&q.t<=r.t).every(q=>matches(q.t,q.rayEvidence.map(x=>x.observationId).sort())))
   .map(r=>({...r.imm,readyAt:r.readyAt}));
  const contacts=fixedHistory.filter(r=>r.readyAt<=asOf&&r.support.every(q=>matches(q.t,q.ids))).flatMap(r=>r.contacts);
  counts.graphTrajectoryInputs+=trajectory.length;counts.graphFixedLagInputs+=contacts.length;
  return {trajectory,fixedLag:{contacts}};
 }
 return {push,graphContext,report:()=>({...counts,fixedReasons:{...fixedReasons},mono:mono.report().counts,monoRejections:mono.report().rejections??{}})};
}
module.exports={route,createRecoveryLane};
