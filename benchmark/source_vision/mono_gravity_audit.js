'use strict';
// Research only. A single fixed camera can constrain metric depth through
// gravitational curvature, but only when curvature is sufficiently resolved.
const {solve}=require('../../engine/vision/glass-ray-fit');
const {ray,valid,inCourt}=require('../../engine/vision/ray-flight');
const norm=x=>Math.hypot(...x),sub=(a,b)=>a.map((v,i)=>v-b[i]),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
function fitMono(frames,{span=.48,maxSigma=.25}={}){
 const t=frames.at(-1)?.t;
 if(!Number.isFinite(t))return {status:'empty'};
 const fs=frames.filter(f=>f.t>=t-span-1e-8);
 if(fs.at(-1).rayEvidence.length!==1)return {status:'not_mono'};
 const camera=fs.at(-1).rayEvidence[0].camera,ss=[];
 for(const f of fs){
  const rs=f.rayEvidence;
  if(rs.length>1)return {status:'mixed'};
  if(!rs.length)continue;
  const r=rs[0];
  if(!valid(r)||r.camera!==camera||r.predicted||r.provenance!=='input_ray')return {status:'mixed'};
  ss.push({t:f.t,r:ray(r),arc:0});
 }
 if(ss.length<10||ss.at(-1).t-ss[0].t<.22||ss.some((s,i)=>i&&s.t-ss[i-1].t>.045+1e-8))return {status:'support'};
 if(ss.some(s=>norm(sub(s.r.origin,ss[0].r.origin))>1e-6))return {status:'moving_camera'};
 const physical=f=>f&&f.points.every(p=>inCourt(p)&&p[2]>=-.03)&&norm(f.velocity[0])<=45&&f.chi<=3&&f.peak<=5;
 const fit=solve(ss,t,null,false);
 if(!physical(fit))return {status:'no_physical_fit'};
 if(fit.sigma>maxSigma||!Number.isFinite(fit.sigma))return {status:'depth_uncertain'};
 // Interleaved fits are stability checks, not independent evidence.
 const a=solve(ss.filter((_,i)=>i%3!==0),t,null,false),b=solve(ss.filter((_,i)=>i%3===0),t,null,false);
 if(!physical(a)||!physical(b)||norm(sub(a.position,b.position))>.20||norm(sub(a.velocity[0],b.velocity[0]))>3)return {status:'unstable'};
 const held=ss.filter((_,i)=>i%3===0).map(s=>{
  const d=s.t-t,p=a.position.map((v,j)=>v+a.velocity[0][j]*d-(j===2?4.905*d*d:0));
  const q=sub(p,s.r.origin),depth=dot(q,s.r.direction);
  return norm(q.map((v,i)=>v-depth*s.r.direction[i]))/Math.max(.003,depth*s.r.angularSigma);
 });
 if(Math.max(...held)>5)return {status:'holdout_rejected'};
 return {status:'conditional_fit',xyz:fit.position,sigma:fit.sigma,velocity:fit.velocity[0],readyAt:Math.max(...fs.map(f=>f.readyAt??f.t)),observed:false,modelAssisted:true,identityCertified:false,confirmed:false,scoreEligible:false};
}
module.exports={fitMono};
