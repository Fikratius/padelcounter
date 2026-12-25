'use strict';
// Measured stereo sequence only. A second bounce is a candidate until
// identity, live rally, first bounce and coverage have been established.
const {uniqueStereo,valid}=require('./ray-flight');
const norm=a=>Math.hypot(...a),sub=(a,b)=>a.map((x,j)=>x-b[j]);
function fit(rows,t){
 const d=rows.map(p=>p.t-t),n=d.length,m=d.reduce((s,x)=>s+x,0)/n,D=d.reduce((s,x)=>s+(x-m)**2,0);
 if(D<1e-8)return null;
 const x=rows.map((p,i)=>p.xyz.map((z,j)=>z+(j===2?4.905*d[i]**2:0))),v=[0,1,2].map(j=>x.reduce((s,q,i)=>s+(d[i]-m)*q[j],0)/D),p=[0,1,2].map(j=>x.reduce((s,q)=>s+q[j],0)/n-v[j]*m);
 const error=Math.max(...x.map((q,i)=>norm(sub(q,p.map((z,j)=>z+v[j]*d[i])))));
 return {p,v,error};
}
function bounce(rows){
 if(rows.length!==7||rows.some((q,i)=>q.sigma>.15||i&&q.t-rows[i-1].t>.045))return null;
 const m=rows[3],a=fit(rows.slice(0,3),m.t),b=fit(rows.slice(4),m.t);
 if(!a||!b||Math.max(a.error,b.error)>.06||[a,b].some(q=>norm(q.v)>35)||a.v[2]>=-1||b.v[2]<=.5||-b.v[2]/a.v[2]>1.05||norm(sub(a.p,b.p))>.12)return null;
 if(Math.max(a.p[2],b.p[2],m.xyz[2])>.16||Math.min(a.p[2],b.p[2])<-.08||norm(sub(a.p,m.xyz))>.12||norm(sub(b.p,m.xyz))>.12)return null;
 const side=Math.sign(m.xyz[1]-10);
 if(!side||Math.min(m.xyz[0],10-m.xyz[0],Math.abs(m.xyz[1]-10),m.xyz[1],20-m.xyz[1])<.25||rows.some(q=>Math.sign(q.xyz[1]-10)!==side))return null;
 return {t:m.t,xyz:m.xyz,side,readyAt:rows.at(-1).readyAt,observationIds:rows.flatMap(q=>q.ids??[]),confirmed:false,scoreEligible:false};
}
function createTerminalBounceCues(){
 let recent=[],segment=[],prior=null,last=-Infinity,lastBounce=-Infinity;
 const events=[],counts={windows:0,bounces:0,doubleBounce:0,brokenContinuity:0,frames:0,validRayHistogram:{},stereoRejected:0,triangulationReasons:{},sigmaRejected:0,stereoAccepted:0,maxConsecutive:0};
 function push(f){
  if(!Number.isFinite(f.t)||f.t<=last||!Number.isFinite(f.readyAt)||f.readyAt<f.t)throw Error('invalid bounce clock');last=f.t;
  const rs=(f.candidates??[]).filter(r=>valid(r)&&r.provenance==='input_ray'&&r.readyAt>=f.t&&r.readyAt<=f.readyAt&&!r.predicted);
  counts.frames++;counts.validRayHistogram[rs.length]=(counts.validRayHistogram[rs.length]??0)+1;
  const st=rs.length===2&&rs[0].camera!==rs[1].camera?uniqueStereo(rs,{onReject:r=>{counts.triangulationReasons[r]=(counts.triangulationReasons[r]??0)+1;}}):null;
  if(!st){if(rs.length===2)counts.stereoRejected++;return null;}
  if(st.sigma>.15){counts.sigmaRejected++;return null;}counts.stereoAccepted++;
  const p={t:f.t,readyAt:f.readyAt,xyz:st.xyz,sigma:st.sigma,ids:rs.map(r=>r.observationId).filter(x=>typeof x==='string'&&x)};
  if(segment.length&&p.t-segment.at(-1).t>.045){recent=[];segment=[];prior=null;counts.brokenContinuity++;}
  segment.push(p);segment=segment.filter(q=>p.t-q.t<=2.2);recent.push(p);if(recent.length>7)recent.shift();
  counts.maxConsecutive=Math.max(counts.maxConsecutive,recent.length);
  if(recent.length<7)return null;counts.windows++;
  const b=bounce(recent);if(!b||b.t-lastBounce<.14)return null;lastBounce=b.t;counts.bounces++;
  let e=null;
  if(prior&&prior.side===b.side&&b.t-prior.t>=.18&&b.t-prior.t<=2){
   const arc=segment.filter(q=>q.t>=prior.t+.025&&q.t<=b.t-.025),a=arc.length>=5?fit(arc,prior.t):null;
   if(a&&a.error<=.10&&norm(a.v)<=35&&arc.every(q=>Math.sign(q.xyz[1]-10)===b.side)){
    e={kind:'double_bounce_candidate',t:b.t,readyAt:b.readyAt,firstBounce:prior,secondBounce:b,conditionalWinnerSide:-b.side,arcObservationIds:arc.flatMap(q=>q.ids),arcMaxResidual:a.error,confirmed:false,scoreEligible:false,assumptions:['same_ball_unverified','receiving_side_assumed','live_rally_unverified']};
    counts.doubleBounce++;events.push(e);prior=null;return e;
   }
  }
  prior=b;events.push({kind:'ground_bounce_candidate',...b});return e;
 }
 return {push,report:()=>({counts:{...counts},events:events.slice(),confirmedPoints:0,scoreEligible:false})};
}
module.exports={bounce,createTerminalBounceCues};
