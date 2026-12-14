'use strict';
// Research: a metric flight may be observable across multiple time-separated
// rays, even if no instantaneous stereo pair passes the normal gate.
// Nothing here is an independent observed position or scoring witness.
const {solve}=require('../../engine/vision/glass-ray-fit');
const {ray,valid,inCourt}=require('../../engine/vision/ray-flight');
const norm=x=>Math.hypot(...x),sub=(a,b)=>a.map((v,i)=>v-b[i]),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
function fitAcross(frames,{span=.48,maxSigma=.25}={}){
 const t=frames.at(-1)?.t;
 if(!Number.isFinite(t)||!frames.at(-1).rayEvidence.length)return {status:'empty'};
 const window=frames.filter(f=>f.t>=t-span-1e-8),ss=[],by=new Map();let side=null;
 for(const f of window){
  if(f.rayEvidence.length>2||new Set(f.rayEvidence.map(r=>r.camera)).size!==f.rayEvidence.length)return {status:'ambiguous'};
  for(const raw of f.rayEvidence){
   if(!valid(raw)||raw.predicted||raw.provenance!=='input_ray')return {status:'invalid'};
   if(side!==null&&raw.side!==side)return {status:'side_change'};side=raw.side;
   const r=ray(raw);if(!by.has(r.camera))by.set(r.camera,[]);const a=by.get(r.camera);
   if(a.length&&norm(sub(a[0].r.origin,r.origin))>1e-6)return {status:'moving'};
   const s={t:f.t,r,arc:0};a.push(s);ss.push(s);
  }
 }
 if(by.size!==2||ss.length<12||[...by.values()].some(a=>a.length<4))return {status:'support'};
 const ts=[...new Set(ss.map(s=>s.t))];
 if(ts.at(-1)-ts[0]<.16||ts.some((v,i)=>i&&v-ts[i-1]>.065+1e-8))return {status:'support'};
 const physical=f=>f&&f.points.every(p=>inCourt(p)&&p[2]>=-.03)&&norm(f.velocity[0])<=45&&f.chi<=3&&f.peak<=5;
 const fit=solve(ss,t,null,false);
 if(!physical(fit))return {status:'no_physical_fit'};
 if(!Number.isFinite(fit.sigma)||fit.sigma>maxSigma)return {status:'depth_uncertain'};
 const train=ss.filter(s=>ts.indexOf(s.t)%3!==0),test=ss.filter(s=>ts.indexOf(s.t)%3===0);
 const a=solve(train,t,null,false);
 if(!physical(a)||norm(sub(a.position,fit.position))>.15||norm(sub(a.velocity[0],fit.velocity[0]))>3)return {status:'unstable'};
 const held=test.map(s=>{
  const d=s.t-t,p=a.position.map((v,j)=>v+a.velocity[0][j]*d-(j===2?4.905*d*d:0));
  const q=sub(p,s.r.origin),depth=dot(q,s.r.direction);
  return depth<=0?Infinity:norm(q.map((v,i)=>v-depth*s.r.direction[i]))/Math.max(.003,depth*s.r.angularSigma);
 });
 if(!held.length||Math.max(...held)>5)return {status:'holdout_rejected'};
 return {status:'conditional_fit',xyz:fit.position,sigma:fit.sigma,velocity:fit.velocity[0],readyAt:Math.max(...window.map(f=>f.readyAt??f.t)),observed:false,modelAssisted:true,identityCertified:false,confirmed:false,scoreEligible:false};
}
module.exports={fitAcross};
