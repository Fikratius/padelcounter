'use strict';
// Experimental camera-to-score bridge. It emits video estimates only.
// Never manufactures independent_verified_sensor or official score proof.
const {fitNetEnding}=require('../vision/net-ending-fit');
const {uniqueStereo,valid}=require('../vision/ray-flight');
const norm=x=>Math.hypot(...x),dist=(a,b)=>norm(a.map((x,i)=>x-b[i]));
const finite=Number.isFinite;
function createAutomaticScoreFlow(){
 let last=-Infinity,lastScan=-Infinity,active=null,rows=[],pending=null,lastAward=-Infinity;
 const decisions=[],reviews=[],counts={frames:0,exchangeStarts:0,scans:0,netFits:0,floorMissing:0,contradictions:0,estimates:0,reviews:0};
 function review(f,reason){
  const e={kind:'review',id:'review:'+active.id,t:f.t,readyAt:f.readyAt,reason,attemptId:active.id,winnerSide:null,confirmed:false,scoreEligible:false};
  reviews.push(e);counts.reviews++;active=null;pending=null;return e;
 }
 function push(f,boundaries=[]){
  if(!finite(f.t)||f.t<=last||!finite(f.readyAt)||f.readyAt<f.t)throw Error('invalid automatic score clock');last=f.t;counts.frames++;
  let unresolved=null;
  for(const e of boundaries){
   if(!finite(e.readyAt)||e.readyAt>f.readyAt||e.t>f.t)continue;
   if(e.kind==='rally_start_candidate'&&e.reason==='opposing_inward_flights'){
    if(active&&active.id===e.attemptId)continue;
    if(active)unresolved=review(f,'new_exchange_before_resolution');
    active={id:e.attemptId,t:e.t,readyAt:e.readyAt,proof:[e.id]};pending=null;counts.exchangeStarts++;
   }else if(e.kind==='exchange_candidate'&&active?.id===e.attemptId){
    active.lastExchange=e.t;active.side=e.departures?.at(-1)?.side??null;active.proof.push(e.id);
   }else if(e.kind==='serve_attempt_candidate'&&active&&e.t>active.t){unresolved=review(f,'new_serve_before_resolution');}
  }
  const rs=(f.candidates??[]).filter(r=>valid(r)&&r.provenance==='input_ray'&&!r.predicted&&finite(r.readyAt)&&r.readyAt>=f.t&&r.readyAt<=f.readyAt);
  const usable=rs.length&&rs.length<=2&&new Set(rs.map(r=>r.camera)).size===rs.length&&rs.every(r=>r.side===rs[0].side);
  const st=usable&&rs.length===2?uniqueStereo(rs):null;
  if(usable)rows.push({t:f.t,readyAt:f.readyAt,rs,st});
  rows=rows.filter(q=>f.t-q.t<=.85+1e-8);
  if(unresolved)return unresolved;
  if(!active)return null;
  if(f.t-(active.lastExchange??active.t)>3)return review(f,'exchange_timeout_without_outcome');
  if(pending){
   const h=pending.h;
   if(st&&f.t>=h.t&&Math.sign(st.xyz[1]-10)!==h.side&&st.sigma<=.2){
    counts.contradictions++;return review(f,'opposite_half_motion_after_net_fit');
   }
   if(st&&st.sigma<=.12&&Math.abs(f.t-h.projectedFloor.t)<=.075&&st.xyz[2]>=-.03&&st.xyz[2]<=.12&&Math.sign(st.xyz[1]-10)===h.side&&dist(st.xyz,h.projectedFloor.xyz)<=.22)
    pending.floor={t:f.t,xyz:st.xyz,ids:rs.map(r=>r.observationId)};
   if(f.t>h.projectedFloor.t+.20){
    if(!pending.floor){counts.floorMissing++;return review(f,'net_fit_without_measured_floor');}
    const floor=pending.floor;
    const e={id:'auto:'+active.id,ballId:'auto-ball:'+active.id,t:floor.t,readyAt:f.readyAt,winnerSide:-h.side,reason:'net_drop_after_exchange_estimate',proof:[...active.proof,'net-fit:'+h.t,...floor.ids.map(String)],confirmed:false,scoreEligible:false,source:'video_estimate',mode:'estimated',estimated:true,netFit:h,floorWitness:floor};
    counts.estimates++;decisions.push(e);lastAward=f.t;active=null;pending=null;return e;
   }
   return null;
  }
  if(!usable||f.t-lastScan<.10-1e-8||f.t-lastAward<.8||rows.length<10||![-1,1].includes(active.side))return null;
  // Limit compute to neighborhoods where a measured position is near the
  // net, or both origins were observed on one half in a mono-only window.
  const own=rows.filter(q=>q.rs[0].side===active.side);
  const near=own.some(q=>q.st&&Math.abs(q.st.xyz[1]-10)<=1.5);
  const twoOrigins=new Set(own.flatMap(q=>q.rs.map(r=>r.camera))).size>=2;
  if(own.length<10||!near&&!twoOrigins)return null;
  lastScan=f.t;counts.scans++;
  const fit=fitNetEnding(rows);
  const hs=fit.hypotheses.filter(h=>h.t>active.lastExchange&&h.side===active.side&&h.t>=active.t&&h.projectedFloor.t>=f.t-.075);
  if(hs.length!==1)return null;
  const h=hs[0];counts.netFits++;
  if(rows.some(q=>q.t>=h.t&&q.st&&q.st.sigma<=.2&&Math.sign(q.st.xyz[1]-10)!==h.side)){counts.contradictions++;return review(f,'opposite_half_motion_after_net_fit');}
  pending={h,floor:null};
  // Existing measured frames are available now, not at the inferred event.
  for(const q of rows)if(q.st&&q.st.sigma<=.12&&Math.abs(q.t-h.projectedFloor.t)<=.075&&q.st.xyz[2]>=-.03&&q.st.xyz[2]<=.12&&Math.sign(q.st.xyz[1]-10)===h.side&&dist(q.st.xyz,h.projectedFloor.xyz)<=.22)
    pending.floor={t:q.t,xyz:q.st.xyz,ids:q.rs.map(r=>r.observationId)};
  return null;
 }
 return {push,report:()=>({counts:{...counts},decisions:JSON.parse(JSON.stringify(decisions)),reviews:JSON.parse(JSON.stringify(reviews)),confirmedPoints:0,scoreEligible:false})};
}
module.exports={createAutomaticScoreFlow};
