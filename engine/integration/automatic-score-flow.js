'use strict';
// Experimental camera-to-score bridge. It emits video estimates only.
// Never manufactures independent_verified_sensor or official score proof.
const {fitNetEnding}=require('../vision/net-ending-fit');
const {fitMonoNetDrop}=require('../vision/mono-net-drop');
const {uniqueStereo,valid,ray}=require('../vision/ray-flight');
const norm=x=>Math.hypot(...x),dist=(a,b)=>norm(a.map((x,i)=>x-b[i]));
const finite=Number.isFinite;
function createAutomaticScoreFlow({monoNetDrop=false,doubleBounceScore=false}={}){
 let last=-Infinity,lastScan=-Infinity,active=null,rows=[],pending=null,lastAward=-Infinity,anchor=null,serveCrossing=null;
 const decisions=[],reviews=[],diagnostics={net:{},mono:{},doubleBounce:{},doubleBounceCases:[]};
 const tally=(bin,key,n=1)=>{bin[key]=(bin[key]??0)+n;};
 const merge=(bin,counts)=>{for(const [k,n] of Object.entries(counts))tally(bin,k,n);};
 const counts={frames:0,exchangeStarts:0,scans:0,netFits:0,monoFits:0,monoEstimates:0,doubleBounceEstimates:0,doubleBounceRejected:0,monoContinuationFrames:0,floorMissing:0,contradictions:0,estimates:0,reviews:0};
 function review(f,reason){
  const e={kind:'review',id:'review:'+active.id,t:f.t,readyAt:f.readyAt,reason,attemptId:active.id,winnerSide:null,confirmed:false,scoreEligible:false};
  reviews.push(e);counts.reviews++;active=null;pending=null;anchor=null;return e;
 }
 function push(f,boundaries=[]){
  if(!finite(f.t)||f.t<=last||!finite(f.readyAt)||f.readyAt<f.t)throw Error('invalid automatic score clock');last=f.t;counts.frames++;
  let unresolved=null;
  for(const e of boundaries){
   if(!finite(e.readyAt)||e.readyAt>f.readyAt||e.t>f.t)continue;
   // A tracked serve crossing consumes segmentation's one start event.
   // Wait for opposing flights on that same attempt before opening it.
   if(e.kind==='serve_attempt_candidate'||e.kind==='rally_start_candidate'||
      (e.kind==='rally_end_candidate'&&e.attemptId===serveCrossing?.attemptId))serveCrossing=null;
   if(e.kind==='rally_start_candidate'&&e.serveObserved&&e.trackId!=null&&e.attemptId&&e.reason==null){
    serveCrossing=e;
    continue;
   }
   const afterCrossing=e.kind==='exchange_candidate'&&serveCrossing&&e.attemptId===serveCrossing.attemptId&&
    e.t>=serveCrossing.t&&e.departures?.length===2&&[-1,1].includes(e.departures[0].side)&&e.departures[0].side===-e.departures[1].side;
   if(afterCrossing||e.kind==='rally_start_candidate'&&e.reason==='opposing_inward_flights'){
    const start=afterCrossing?serveCrossing:e;
    serveCrossing=null;
    if(active&&active.id===e.attemptId)continue;
    if(active)unresolved=review(f,'new_exchange_before_resolution');
    active={id:e.attemptId,t:start.t,readyAt:e.readyAt,proof:[start.id]};pending=null;anchor=null;counts.exchangeStarts++;
   }
   if(e.kind==='exchange_candidate'&&active?.id===e.attemptId){
    active.lastExchange=e.t;active.lastSupport=f.t;active.side=e.departures?.at(-1)?.side??null;active.proof.push(e.id);
   }else if(active&&!pending&&active.id===e.attemptId&&
     ['net_crossing_candidate','recovered_flight_candidate'].includes(e.kind)&&
     e.from>=active.lastExchange&&e.from<e.to&&e.to<=f.t&&e.readyAt===f.readyAt&&
     e.from<=(active.lastSupport??active.lastExchange)+.5&&e.scoreEligible===false&&
     e.confirmed===false&&e.observationIds?.length>=10){
    active.lastSupport=f.t;
    counts.delayedContinuations=(counts.delayedContinuations??0)+1;
   }else if(e.kind==='serve_attempt_candidate'&&active&&e.t>active.t){unresolved=review(f,'new_serve_before_resolution');}
  }
  const rs=(f.candidates??[]).filter(r=>valid(r)&&r.provenance==='input_ray'&&!r.predicted&&finite(r.readyAt)&&r.readyAt>=f.t&&r.readyAt<=f.readyAt);
  const usable=rs.length&&rs.length<=2&&new Set(rs.map(r=>r.camera)).size===rs.length&&rs.every(r=>r.side===rs[0].side);
  const st=usable&&rs.length===2?uniqueStereo(rs):null;
  // Direct short-interval movement can keep an already-open advisory
  // exchange alive. Do not equate loss of a new exchange cue with a dead
  // ball. This does not certify identity or introduce a scoring fact.
  const prior=rows.at(-1),dt=prior?f.t-prior.t:Infinity;
  if(active&&st&&prior?.st&&st.sigma<=.35&&prior.st.sigma<=.35&&
    dt>=.009&&dt<=.12&&prior.rs[0].side===rs[0].side&&
    f.t-(active.lastSupport??active.lastExchange??active.t)<=.5){
   const speed=dist(st.xyz,prior.st.xyz)/dt;
   if(speed>=2&&speed<=45){
    active.lastSupport=f.t;
    // The pair is measured. Gravity-corrected velocity is an estimate,
    // kept with the acquisition time and never advanced using mono.
    anchor={t:f.t,xyz:st.xyz,side:rs[0].side,v:st.xyz.map((x,j)=>(x-prior.st.xyz[j])/dt-(j===2?4.905*dt:0))};
   }else anchor=null;
  }
  if(active&&st&&anchor&&anchor.t!==f.t)anchor=null;
  if(active&&!pending&&usable&&rs.length===1&&anchor){
   const d=f.t-anchor.t,r=ray(rs[0]);
   if(d>0&&d<=.22+1e-8&&r.side===anchor.side&&f.t-(active.lastSupport??active.lastExchange??active.t)<=.5){
    const p=anchor.xyz.map((x,j)=>x+d*anchor.v[j]-(j===2?4.905*d*d:0));
    const delta=p.map((x,j)=>x-r.origin[j]),depth=delta.reduce((a,x,j)=>a+x*r.direction[j],0);
    // No continuation across a possible contact or outside court.
    const physical=[anchor.xyz,p].every(q=>q[0]>.10&&q[0]<9.90&&q[1]>.10&&q[1]<19.90&&q[2]>.10&&q[2]<7&&Math.sign(q[1]-10)===anchor.side&&Math.abs(q[1]-10)>.10);
    if(physical&&depth>0&&norm(delta.map((x,j)=>x-depth*r.direction[j]))<=.08+d*.65){
     active.lastSupport=f.t;counts.monoContinuationFrames++;
    }
   }
  }
  const rec=f.recoveryCue;
  if(active&&!pending&&anchor&&usable&&rs.length===1&&rec?.confirmed===false&&rec.scoreEligible===false&&rec.observed===false&&
     rec.t===f.t&&rec.readyAt<=f.readyAt&&rec.observationId===rs[0].observationId&&rec.side===anchor.side&&rec.side===rs[0].side&&
     f.t-anchor.t>0&&f.t-anchor.t<=.5&&f.t-(active.lastSupport??active.lastExchange??active.t)<=.5&&
     dist(rec.xyz,anchor.xyz.map((x,j)=>x+(f.t-anchor.t)*anchor.v[j]-(j===2?4.905*(f.t-anchor.t)**2:0)))<=.35){
   active.lastSupport=f.t;counts.recoveryContinuationFrames=(counts.recoveryContinuationFrames??0)+1;
  }
  if(usable)rows.push({t:f.t,readyAt:f.readyAt,rs,st});
  rows=rows.filter(q=>f.t-q.t<=.85+1e-8);
  const bc=f.bounceCue;
  const bounceCandidate=doubleBounceScore&&bc?.kind==='double_bounce_candidate';
  function auditBounce(reasons){
   for(const reason of reasons)tally(diagnostics.doubleBounce,reason);
   diagnostics.doubleBounceCases.push({t:bc.t,readyAt:f.readyAt,attemptId:active?.id??null,lastExchange:active?.lastExchange??null,lastSide:active?.side??null,bounceSide:bc.firstBounce?.side??null,reasons});
  }
  if(unresolved){if(bounceCandidate)auditBounce(['boundary_conflict']);return unresolved;}
  if(!active){if(bounceCandidate)auditBounce(['no_active_exchange']);return null;}
  if(f.t-Math.max(active.lastSupport??-Infinity,active.lastExchange??active.t)>3){
   if(bounceCandidate)auditBounce(['exchange_timeout']);return review(f,'exchange_timeout_without_outcome');
  }
  if(doubleBounceScore&&bc?.kind==='double_bounce_candidate'){
   // An observed bounce sequence is still an estimate. Require an open
   // exchange, last departure from the opposite half, and no new departure
   // since the first bounce. Never infer winner solely from a quiet player.
   const a=bc.firstBounce,b=bc.secondBounce;
   const ids=[...new Set([...(a?.observationIds??[]),...(b?.observationIds??[]),...(bc.arcObservationIds??[])])];
   const checks={
    valid_bounce_sides:!!(a&&b&&[-1,1].includes(a.side)&&b.side===a.side&&bc.conditionalWinnerSide===-a.side),
    receiving_side_matches:!!(a&&active.side===-a.side),
    exchange_precedes_bounce:!!(a&&finite(active.lastExchange)&&active.lastExchange<a.t&&a.t>=active.t),
    valid_bounce_interval:!!(a&&b&&b.t===bc.t&&b.t-a.t>=.18&&b.t-a.t<=2),
    observation_available:!!(b&&bc.readyAt>=b.t&&bc.readyAt<=f.readyAt&&b.t<=f.t&&f.t-b.t<=.20),
    arc_residual:finite(bc.arcMaxResidual)&&bc.arcMaxResidual<=.10,
    observation_count:ids.length>=14,
    no_pending_net:!pending
   };
   const reasons=Object.keys(checks).filter(k=>!checks[k]);
   auditBounce(reasons.length?reasons:['accepted_estimate']);
   const ok=reasons.length===0;
   if(ok&&!pending){
    const e={id:'auto:'+active.id,ballId:'auto-ball:'+active.id,t:b.t,readyAt:f.readyAt,winnerSide:-a.side,
     reason:'continuous_double_bounce_after_exchange_estimate',proof:[...active.proof,...ids],confirmed:false,scoreEligible:false,
     source:'video_estimate',mode:'estimated',estimated:true,bounceCue:bc};
    if(bc.flightBridge)counts.bridgedEstimates=(counts.bridgedEstimates??0)+1;
    counts.estimates++;counts.doubleBounceEstimates++;decisions.push(e);lastAward=f.t;active=null;pending=null;anchor=null;return e;
   }
   counts.doubleBounceRejected++;
  }
  if(pending){
   const h=pending.h;
   if(f.t>=h.t&&usable&&rs.some(r=>r.side!==h.side)){
    counts.contradictions++;return review(f,'opposite_half_motion_after_net_fit');
   }
   if(st&&st.sigma<=.12&&Math.abs(f.t-h.projectedFloor.t)<=.075&&st.xyz[2]>=-.03&&st.xyz[2]<=.12&&Math.sign(st.xyz[1]-10)===h.side&&dist(st.xyz,h.projectedFloor.xyz)<=.22)
    pending.floor={t:f.t,xyz:st.xyz,ids:rs.map(r=>r.observationId)};
   if(pending.mono&&usable&&f.t>h.lastObserved+.001&&f.t<=h.projectedFloor.t+.05){
    const d=f.t-h.t,p=h.xyz.map((x,j)=>x+d*h.postVelocity[j]-(j===2?4.905*d*d:0));
    const {ray}=require('../vision/ray-flight');
    if(rs.some(q=>{const r=ray(q),delta=p.map((x,j)=>x-r.origin[j]),z=delta.reduce((a,x,j)=>a+x*r.direction[j],0);return z<=.045||norm(delta.map((x,j)=>x-z*r.direction[j]))>.15;})){
     counts.contradictions++;return review(f,'contradictory_late_mono_bearing');
    }
   }
   if(f.t>h.projectedFloor.t+.20){
    if(!pending.floor&&!pending.mono){counts.floorMissing++;return review(f,'net_fit_without_measured_floor');}
    const floor=pending.floor??{...h.projectedFloor,ids:[],observed:false};
    const monoOnly=!pending.floor;
    if(monoOnly)counts.monoEstimates++;
    const e={id:'auto:'+active.id,ballId:'auto-ball:'+active.id,t:floor.t,readyAt:f.readyAt,winnerSide:-h.side,reason:monoOnly?'mono_net_drop_projected_floor_estimate':'net_drop_after_exchange_estimate',proof:[...active.proof,'net-fit:'+h.t,...(h.postRayIds??[]).map(String),...floor.ids.map(String)],confirmed:false,scoreEligible:false,source:'video_estimate',mode:'estimated',estimated:true,netFit:h,floorWitness:monoOnly?null:floor,projectedFloor:monoOnly?floor:null};
    counts.estimates++;decisions.push(e);lastAward=f.t;active=null;pending=null;anchor=null;return e;
   }
   return null;
  }
  const tail=rows.slice(-5);
  const monoReady=monoNetDrop&&tail.length===5&&tail[1].t-tail[0].t>=.08&&tail[1].t-tail[0].t<=.36&&tail.slice(1).every((q,i,a)=>q.rs[0].side===active.side&&(!i||q.t-a[i-1].t<=.045))&&tail.slice(1).some(q=>q.rs.length===1);
  if(!usable||!monoReady&&f.t-lastScan<.10-1e-8||f.t-lastAward<.8||rows.length<10||![-1,1].includes(active.side))return null;
  // Limit compute to neighborhoods where a measured position is near the
  // net, or both origins were observed on one half in a mono-only window.
  const own=rows.filter(q=>q.rs[0].side===active.side);
  const near=own.some(q=>q.st&&Math.abs(q.st.xyz[1]-10)<=1.5);
  const twoOrigins=new Set(own.flatMap(q=>q.rs.map(r=>r.camera))).size>=2;
  if(own.length<10||!near&&!twoOrigins)return null;
  lastScan=f.t;counts.scans++;
  const fit=fitNetEnding(rows);merge(diagnostics.net,fit.counts);
  const hs=fit.hypotheses.filter(h=>h.t>active.lastExchange&&h.side===active.side&&h.t>=active.t&&h.projectedFloor.t>=f.t-.075);
  let mono=false;
  if(!hs.length&&monoNetDrop){
   // Additional post-contact bearing evidence, not mere disappearance.
   // No fallback when the regular fit has competing solutions.
   const mf=fitMonoNetDrop(rows);merge(diagnostics.mono,mf.counts);
   hs.push(...mf.hypotheses.filter(h=>h.t>active.lastExchange&&h.side===active.side&&h.t>=active.t&&h.projectedFloor.t>=f.t-.075));
   mono=hs.length===1;
  }
  if(hs.length!==1)return null;
  const h=hs[0];counts.netFits++;if(mono)counts.monoFits++;
  if(rows.some(q=>q.t>=h.t&&q.rs.some(r=>r.side!==h.side))){counts.contradictions++;return review(f,'opposite_half_motion_after_net_fit');}
  pending={h,floor:null,mono};
  // Existing measured frames are available now, not at the inferred event.
  for(const q of rows)if(q.st&&q.st.sigma<=.12&&Math.abs(q.t-h.projectedFloor.t)<=.075&&q.st.xyz[2]>=-.03&&q.st.xyz[2]<=.12&&Math.sign(q.st.xyz[1]-10)===h.side&&dist(q.st.xyz,h.projectedFloor.xyz)<=.22)
    pending.floor={t:q.t,xyz:q.st.xyz,ids:q.rs.map(r=>r.observationId)};
  return null;
 }
 return {push,report:()=>({counts:{...counts},diagnostics:JSON.parse(JSON.stringify(diagnostics)),decisions:JSON.parse(JSON.stringify(decisions)),reviews:JSON.parse(JSON.stringify(reviews)),confirmedPoints:0,scoreEligible:false})};
}
module.exports={createAutomaticScoreFlow};
