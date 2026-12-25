'use strict';
// Integrate existing physical estimators on measured rays. Never promote a
// model-assisted position to a measurement or terminal fact.
const {createIMMFlightTracker}=require('../vision/imm-flight');
const {createMonoFlightSupport}=require('../vision/mono-flight-support');
const {smoothFixedLag}=require('../vision/fixed-lag');
const {valid}=require('../vision/ray-flight');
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
function createRecoveryLane({lag=.5}={}){
 const imm=createIMMFlightTracker({temporal:true,depthMixture:true});
 const mono=createMonoFlightSupport();
 const counts={frames:0,usableFrames:0,immHypothesisFrames:0,immMonoFrames:0,immAmbiguousFrames:0,immEventFrames:0,monoFits:0,fixedLagAttempts:0,fixedLagPositions:0,fixedLagContacts:0,continuations:0,conflicts:0,graphTrajectoryInputs:0,graphFixedLagInputs:0};
 const fixedReasons={};
 let history=[],fixedHistory=[],lastFit=-Infinity;
 function push(f,q){
  counts.frames++;
  const routed=route(f,q.selected);
  // No ambiguous multi-pair set is force-fed into the single-association IMM.
  const rs=routed.rays.length<=2&&new Set(routed.rays.map(r=>r.camera)).size===routed.rays.length&&new Set(routed.rays.map(r=>r.side)).size<=1&&routed.rays.every(r=>valid(r)&&r.provenance==='input_ray'&&!r.predicted)?routed.rays:[];
  counts.usableFrames+=+!!rs.length;
  const x=imm.step({t:f.t,rayEvidence:rs});
  counts.immHypothesisFrames+=+!!x.hypotheses.length;counts.immMonoFrames+=+(x.status==='mono'||x.status==='weak_stereo'||x.status==='temporal');counts.immAmbiguousFrames+=+(x.status==='ambiguous');counts.immEventFrames+=+!!x.eventHypothesis;
  const m=mono.push({...f,candidates:rs});counts.monoFits+=+!!m;
  history.push({t:f.t,readyAt:f.readyAt,rayEvidence:rs,imm:x});history=history.filter(r=>f.t-r.t<=lag+.12);
  let fixed=null;
  if(history.length>=10&&f.t-lastFit>=.1&&history.slice(-3).every(r=>r.rayEvidence.length===2)&&history.at(-4)?.rayEvidence.length!==2&&history.some(r=>r.rayEvidence.length===1||(process.env.SWOOSH_FULL_OCCLUSION_SHADOW==='1'&&!r.rayEvidence.length))){
   lastFit=f.t;counts.fixedLagAttempts++;fixed=smoothFixedLag(history,{lag,fullOcclusionShadow:process.env.SWOOSH_FULL_OCCLUSION_SHADOW==='1'});for(const [k,v] of Object.entries(fixed.status??{}))fixedReasons[k]=(fixedReasons[k]??0)+v;if(!Object.keys(fixed.status??{}).length)fixedReasons.noEligibleWindow=(fixedReasons.noEligibleWindow??0)+1;counts.fixedLagPositions+=fixed.positions.length;counts.fixedLagContacts+=fixed.contacts.length;
   if(fixed.contacts.length)fixedHistory.push({contacts:fixed.contacts,support:history.map(r=>({t:r.t,ids:r.rayEvidence.map(q=>q.observationId).sort()})),readyAt:f.readyAt});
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
  return {...routed,continuation,summary:{imm:x.status,immHypotheses:x.hypotheses.length,monoFit:!!m,fixedLag:fixed?.status??null,continuation:continuation?.source??null}};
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
