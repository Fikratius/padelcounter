'use strict';
// Independent post-tracking audit. Scores are heuristic support, not calibrated
// identity probabilities. Same-camera embeddings only; no fabricated witnesses.
const finite=Number.isFinite,vec=(a,n)=>Array.isArray(a)&&a.length===n&&a.every(finite),norm=a=>Math.hypot(...a),sub=(a,b)=>a.map((x,i)=>x-b[i]),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),G=9.81;
const proof=p=>['panasonic:'+p.frame+':'+p.a.join(','),'gopro:'+p.gopro_frame+':'+p.b.join(',')];
const original=p=>p?.source==='two_source_rays'&&vec(p.xyz,3)&&vec(p.a,2)&&vec(p.b,2)&&Number.isInteger(p.frame)&&p.frame>=0&&Number.isInteger(p.gopro_frame)&&p.gopro_frame>=0&&finite(p.sep)&&p.sep>=0&&p.sep<=.06&&finite(p.clockResidual)&&Math.abs(p.clockResidual)<=.008&&finite(p.angle)&&p.angle>=.05;
function embedding(b){
 if(typeof b!=='string')return null;
 const v=Array.from(Buffer.from(b,'base64'),x=>x>127?x-256:x);
 if(v.length!==32||norm(v)<1)return null;
 return v.map(x=>x/norm(v));
}
function candidate(row,frame,uv){
 if(!row||row.frame!==frame||!Array.isArray(row.ball)||!Array.isArray(row.scores)||!Array.isArray(row.emb)||row.ball.length!==row.scores.length||row.ball.length!==row.emb.length)return {status:'missing_scored_frame'};
 const matches=row.ball.map((p,i)=>({p,i})).filter(({p})=>Array.isArray(p)&&p.length>=2&&vec(p.slice(0,2),2)&&norm(sub(p.slice(0,2),uv))<.001);
 if(matches.length!==1)return {status:matches.length?'duplicate_pixel_candidate':'pixel_provenance_mismatch'};
 const i=matches[0].i,s=row.scores[i],e=embedding(row.emb[i]);
 if(!finite(s)||s<0||s>1||!e)return {status:'missing_cnn_evidence'};
 const rivals=row.ball.flatMap((p,j)=>j!==i&&Array.isArray(p)&&vec(p.slice(0,2),2)&&finite(row.scores[j])&&norm(sub(p.slice(0,2),uv))>5?[{uv:p.slice(0,2),score:row.scores[j],i:j}]:[]);
 const unknownRivals=row.ball.some((p,j)=>j!==i&&Array.isArray(p)&&vec(p.slice(0,2),2)&&norm(sub(p.slice(0,2),uv))>5&&!finite(row.scores[j]));
 return {status:'observed_candidate',i,score:s,embedding:e,uv:uv.slice(),rivals,unknownRivals};
}
function assessPair(p,a,b){
 if(!original(p))return {status:'missing_original_stereo'};
 const views=[candidate(a,p.frame,p.a),candidate(b,p.gopro_frame,p.b)];
 if(views.some(x=>x.status!=='observed_candidate'))return {status:views.find(x=>x.status!=='observed_candidate').status};
 // Rival gate checks all scored alternatives, not only the MHT winner.
 // Conservative abstention if any distinct proposal is similarly plausible.
 if(views.some(x=>x.unknownRivals))return {status:'unscored_rival'};
 if(views.some(x=>x.score<.65))return {status:'weak_appearance'};
 if(views.some(x=>x.rivals.some(r=>r.score>=x.score-.15)))return {status:'competing_ball_candidates'};
 return {status:'supported_pair',views};
}
function createIdentityAudit(){
 let prior=null,serial=0,frames=0,supported=0,longest=0,run=0,links=0;
 const counts={},segments=[];let active=null;
 const count=k=>counts[k]=(counts[k]??0)+1;
 function close(){if(active){segments.push({...active});active=null;}prior=null;run=0;}
 function step(row,a,b){
  frames++;const p=row.modes?.['rate-aware']?.source?.p;
  const pair=assessPair(p,a,b);
  if(pair.status!=='supported_pair'){count(pair.status);close();return {status:pair.status,identityCertified:false};}
  if(!finite(row.t)||p.frame!==row.frame){count('source_clock_mismatch');close();return {status:'source_clock_mismatch',identityCertified:false};}
  const cur={t:row.t,p,views:pair.views};
  let why='new_segment';
  if(prior){
   const dt=cur.t-prior.t;
   if(dt<=0||dt>.045||p.frame!==prior.p.frame+1||p.gopro_frame<=prior.p.gopro_frame)why='unobserved_gap_or_frame_reuse';
   else if(norm(sub(p.xyz,prior.p.xyz))>45*dt+.08)why='spatial_discontinuity';
   else if(cur.views.some((v,i)=>dot(v.embedding,prior.views[i].embedding)<.75))why='appearance_discontinuity';
   else why='linked';
  }
  if(why!=='linked'){close();active={id:'candidate-ball-'+(++serial),start:row.t,end:row.t,frames:0};count(why);}
  else links++;
  prior=cur;supported++;run++;longest=Math.max(longest,run);active.end=row.t;active.frames++;
  return {status:'supported_pair',segmentId:active.id,link:why,identityCertified:false,proof:proof(p)};
 }
 function report(){return {frames,supported,links,longestRun:longest,segments:[...segments,...(active?[{...active}]:[])],reasons:{...counts},identityCertified:false};}
 return {step,report};
}
function arc(rows,t){
 const ts=rows.map(q=>q.t-t),m=ts.reduce((s,x)=>s+x,0)/ts.length,d=ts.reduce((s,x)=>s+(x-m)**2,0);
 if(d<1e-8)return null;
 const c=[0,1,2].map(j=>{const y=rows.map((q,i)=>q.p.xyz[j]+(j===2?.5*G*ts[i]**2:0)),a=y.reduce((s,x)=>s+x,0)/y.length,v=y.reduce((s,x,i)=>s+(ts[i]-m)*(x-a),0)/d;return [a-v*m,v];});
 const p=c.map(x=>x[0]),v=c.map(x=>x[1]);
 return {p,v,error:Math.max(...rows.map((q,i)=>norm(sub(q.p.xyz,p.map((x,j)=>x+v[j]*ts[i]-(j===2?.5*G*ts[i]**2:0))))))};
}
function distanceToSegment(p,a,b){
 const v=sub(b,a),d=dot(v,v);if(d<1)return Infinity;
 const u=Math.max(0,Math.min(1,dot(sub(p,a),v)/d));
 return norm(sub(p,a.map((x,i)=>x+u*v[i])));
}
function racketMatch(row,frame,uv){
 if(row?.frame!==frame||!Array.isArray(row.rackets))return null;
 // Independent racket detector must observe actual racket-head segment in
 // original calibrated image coordinates. Player boxes are not rackets.
 const candidates=row.rackets.filter(r=>r.observed===true&&r.source==='original_racket_pixels'&&typeof r.playerId==='string'&&r.playerId&&typeof r.proof==='string'&&r.proof&&vec(r.a,2)&&vec(r.b,2)&&norm(sub(r.a,r.b))>=2&&finite(r.pixelError)&&r.pixelError>=0&&r.pixelError<=3&&distanceToSegment(uv,r.a,r.b)<=4+r.pixelError);
 return candidates.length===1?candidates[0]:null;
}
function assessRacket(rows,rackets={}){
 const review=reason=>({status:'review',reason});
 if(!Array.isArray(rows)||rows.length!==7||rows.some(q=>!original(q?.p)||!finite(q.t)||!finite(q.readyAt)||q.readyAt<q.t))return review('missing_original_stereo');
 if(rows.some((q,i)=>i&&(q.t<=rows[i-1].t||q.t-rows[i-1].t>.045||q.p.frame!==rows[i-1].p.frame+1||q.p.gopro_frame<=rows[i-1].p.gopro_frame)))return review('gap_or_reused_frame');
 const m=rows[3],a=arc(rows.slice(0,3),m.t),b=arc(rows.slice(4),m.t),p=m.p.xyz;
 if(!a||!b||Math.max(a.error,b.error)>.035||norm(a.v)>45||norm(b.v)>45||norm(sub(a.p,b.p))>.09||[a,b].some(q=>norm(sub(q.p,p))>.09))return review('inconsistent_measured_arcs');
 // Exclude the court surfaces. A body/ball/unknown collision can still
 // create a similar impulse, so motion alone never proves racket contact.
 if(p[2]<.25||p[2]>3.5||Math.min(p[0],10-p[0],p[1],20-p[1])<.45||Math.abs(p[1]-10)<.55)return review('surface_or_boundary_alternative');
 const impulse=norm(sub(a.v,b.v));if(impulse<8)return review('weak_impulse');
 const ids=new Set(rows.map(q=>q.identity?.segmentId));
 const linked=ids.size===1&&typeof [...ids][0]==='string'&&rows.every(q=>q.identity?.status==='supported_pair');
 const evidence={t:m.t,readyAt:Math.max(...rows.map(q=>q.readyAt)),xyz:p,side:p[1]<10?-1:1,impulse,preVelocity:a.v,postVelocity:b.v,proof:rows.flatMap(q=>proof(q.p)),segmentId:linked?[...ids][0]:null,confirmed:false,identityCertified:false,legalContact:null};
 if(!linked)return {status:'impulse_candidate',reason:'identity_unresolved',evidence};
 const ra=racketMatch(rackets.panasonic,m.p.frame,m.p.a),rb=racketMatch(rackets.gopro,m.p.gopro_frame,m.p.b);
 if(!ra||!rb)return {status:'impulse_candidate',reason:'missing_unique_two_view_racket_pixels',evidence};
 if(ra.playerId!==rb.playerId)return {status:'impulse_candidate',reason:'racket_player_conflict',evidence};
 return {status:'racket_supported_unverified',reason:'calibration_identity_legality_unverified',evidence:{...evidence,playerId:ra.playerId,proof:[...evidence.proof,ra.proof,rb.proof]}};
}
module.exports={candidate,assessPair,createIdentityAudit,assessRacket};
