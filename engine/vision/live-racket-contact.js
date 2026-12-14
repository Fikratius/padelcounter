'use strict';
// Causal candidate extraction. A velocity discontinuity and an observed
// racket head are separate inputs; neither a player box nor a predicted
// position may stand in for the racket. Not a verified-event producer.
const {uniqueStereo,valid}=require('./ray-flight');
const norm=a=>Math.hypot(...a),sub=(a,b)=>a.map((x,j)=>x-b[j]),dot=(a,b)=>a.reduce((s,x,j)=>s+x*b[j],0);
const vec=a=>Array.isArray(a)&&a.length===3&&a.every(Number.isFinite),finite=Number.isFinite;
function arc(rows,t){
 const dt=rows.map(q=>q.t-t),n=dt.length,m=dt.reduce((s,x)=>s+x,0)/n,d=dt.reduce((s,x)=>s+(x-m)**2,0);
 if(d<1e-8)return null;
 const x=rows.map((q,i)=>q.xyz.map((z,j)=>z+(j===2?4.905*dt[i]**2:0))),v=[0,1,2].map(j=>x.reduce((s,q,i)=>s+(dt[i]-m)*q[j],0)/d),p=[0,1,2].map(j=>x.reduce((s,q)=>s+q[j],0)/n-v[j]*m);
 const error=Math.max(...x.map((q,i)=>norm(sub(q,p.map((z,j)=>z+v[j]*dt[i])))));
 // Conservative additive slope bounds given the input positional bounds.
 const velocityError=rows.reduce((s,q,i)=>s+Math.abs(dt[i]-m)*q.errorBound,0)/d;
 const positionError=rows.reduce((s,q,i)=>s+Math.abs(1/n-m*(dt[i]-m)/d)*q.errorBound,0);
 return {p,v,error,velocityError,positionError};
}
function assess(rows,heads=[],asOf=Infinity){
 const fail=reason=>({status:'review',reason,confirmed:false,scoreEligible:false});
 if(rows.length!==7||rows.some((q,i)=>!finite(q.t)||!finite(q.readyAt)||q.readyAt<q.t||q.readyAt>asOf||!vec(q.xyz)||!finite(q.errorBound)||q.errorBound<0||q.errorBound>.12||i&&(q.t<=rows[i-1].t||q.t-rows[i-1].t>.045)))return fail('missing_contiguous_measured_ball');
 const m=rows[3],a=arc(rows.slice(0,3),m.t),b=arc(rows.slice(4),m.t);
 if(!a||!b||Math.max(a.error,b.error)>.06||[a,b].some(q=>norm(q.v)>45||norm(sub(q.p,m.xyz))>.12)||norm(sub(a.p,b.p))>.12)return fail('inconsistent_flight_arcs');
 const impulse=norm(sub(a.v,b.v)),lower=impulse-a.velocityError-b.velocityError;
 if(lower<5)return fail('impulse_not_resolved');
 const p=m.xyz,e=m.errorBound+Math.max(a.positionError,b.positionError),side=Math.sign(p[1]-10);
 if(!side||p[2]-e<.25||p[2]+e>3.5||Math.min(p[0],10-p[0],p[1],20-p[1],Math.abs(p[1]-10))-e<.45)return fail('surface_alternative');
 const supported=heads.filter(h=>h.observed===true&&h.source==='measured_racket_head'&&typeof h.playerId==='string'&&h.playerId&&Array.isArray(h.proof)&&h.proof.length>=2&&h.proof.every(x=>typeof x==='string'&&x)&&new Set(h.proof).size===h.proof.length&&vec(h.xyz)&&vec(h.normal)&&Math.abs(norm(h.normal)-1)<.01&&finite(h.radius)&&h.radius>=.09&&h.radius<=.16&&finite(h.errorBound)&&h.errorBound>=0&&h.errorBound<=.05&&finite(h.t)&&finite(h.readyAt)&&h.readyAt>=h.t&&h.readyAt<=asOf&&Math.abs(h.t-m.t)<=.012&&h.side===side);
 const candidates=[];
 for(const h of supported){
  const delta=sub(p,h.xyz),plane=Math.abs(dot(delta,h.normal)),radial=Math.sqrt(Math.max(0,norm(delta)**2-plane**2));
  // A padel face/edge encounter has to be plausible in both axial and
  // radial dimensions. Tolerances are bounds, not a probability.
  const bound=e+h.errorBound+45*Math.abs(h.t-m.t);
  if(plane<=.0325+.019+bound&&radial<=h.radius+.0325+bound)candidates.push({playerId:h.playerId,headTime:h.t,plane,radial,bound,proof:h.proof});
 }
 const owners=[...new Set(candidates.map(q=>q.playerId))];
 const reason=owners.length===1?'racket_head_and_impulse_supported':owners.length>1?'competing_racket_owners':supported.length?'racket_head_geometry_mismatch':'missing_measured_racket_head';
 return {status:owners.length===1?'supported_unverified':'impulse_only',reason,t:m.t,readyAt:Math.max(...rows.map(q=>q.readyAt),...supported.map(q=>q.readyAt)),xyz:p,side,impulse,impulseLower:lower,playerId:owners.length===1?owners[0]:null,candidates,confirmed:false,identityCertified:false,scoreEligible:false};
}
function createLiveRacketAudit(){
 let recent=[],heads=[],last=-Infinity,lastEvent=-Infinity;
 const counts={},events=[];
 function push(f){
  if(!finite(f.t)||f.t<=last||!finite(f.readyAt)||f.readyAt<f.t)throw Error('invalid racket audit clock');
  last=f.t;heads=heads.concat((f.rackets??[]).filter(h=>h.readyAt<=f.readyAt&&h.t<=f.t)).filter(h=>f.t-h.t<=.25);
  const rs=(f.candidates??[]).filter(r=>valid(r)&&r.provenance==='input_ray'&&!r.predicted&&r.readyAt<=f.readyAt);
  const st=rs.length===2&&rs[0].camera!==rs[1].camera?uniqueStereo(rs):null;
  if(!st||st.sigma>.12){recent=[];return null;}
  if(recent.length&&f.t-recent.at(-1).t>.045)recent=[];
  // Virtual stereo sigma is a heuristic scale, not a certified
  // measurement bound. The result remains advisory even when supported.
  recent.push({t:f.t,readyAt:f.readyAt,xyz:st.xyz,errorBound:Math.max(.003,st.sigma)});
  if(recent.length>7)recent.shift();if(recent.length<7)return null;
  const q=assess(recent,heads,f.readyAt);
  counts[q.reason]=(counts[q.reason]??0)+1;
  if(q.t!==undefined&&q.t-lastEvent>.09){lastEvent=q.t;events.push(q);return q;}
  return null;
 }
 return {push,report:()=>({counts:{...counts},events:events.slice(),confirmedContacts:0,scoreEligible:false})};
}
module.exports={assess,createLiveRacketAudit};
