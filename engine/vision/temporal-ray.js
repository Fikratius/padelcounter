'use strict';
// Weighted multi-frame ray fit. No new sensor observations are fabricated.
// Assumes one uninterrupted ballistic flight and independent angular noise;
// uncertainty is an engineering estimate, not a calibrated probability.
const {ray,valid,inCourt}=require('./ray-flight');
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=a=>Math.hypot(...a);
const G=[0,0,-9.81],N=6;
function inverse(A){
 const M=A.map((r,i)=>[...r,...Array.from({length:N},(_,j)=>+(i===j))]);
 for(let k=0;k<N;k++){
  let j=k;for(let i=k+1;i<N;i++)if(Math.abs(M[i][k])>Math.abs(M[j][k]))j=i;
  if(Math.abs(M[j][k])<1e-10)return null;
  [M[k],M[j]]=[M[j],M[k]];const q=M[k][k];M[k]=M[k].map(x=>x/q);
  for(let i=0;i<N;i++)if(i!==k){const v=M[i][k];M[i]=M[i].map((x,j)=>x-v*M[k][j]);}
 }
 return M.map(r=>r.slice(N));
}
function solve(samples,t,initial=null){
 const A=Array.from({length:N},()=>Array(N).fill(0)),B=Array(N).fill(0);
 for(const {t:time,r} of samples){
  const dt=time-t,d=r.direction,O=r.origin;
  const predicted=initial?initial.slice(0,3).map((x,i)=>x+dt*initial[i+3]+.5*dt*dt*G[i]):null;
  const depth=predicted?dot(predicted.map((x,i)=>x-O[i]),d):7;
  if(depth<=0)return null;
  const w=1/Math.max(.004,depth*r.angularSigma)**2;
  for(let i=0;i<3;i++){
   const h=Array.from({length:3},(_,j)=>+(i===j)-d[i]*d[j]),v=[...h,...h.map(x=>x*dt)];
   const y=dot(h,O.map((x,j)=>x-.5*dt*dt*G[j]));
   for(let j=0;j<N;j++){B[j]+=w*v[j]*y;for(let k=0;k<N;k++)A[j][k]+=w*v[j]*v[k];}
  }
 }
 const P=inverse(A);if(!P)return null;const x=P.map(r=>dot(r,B));if(!x.every(Number.isFinite))return null;
 return {x,P};
}
function fitTemporal(frames,{minSpan=.10,maxSpan=.28,maxSigma=.45}={}){
 return fitFrames(frames,{minSpan,maxSpan,maxSigma},false);
}
// Only for advisory estimates near the housing. The wide baseline in
// angle at short range permits a brief single-camera tail. Do not relax
// the coverage requirements of fitTemporal for normal tracking.
function fitClosingRays(frames){
 return fitFrames(frames,{minSpan:.115,maxSpan:.22,maxSigma:.23},true);
}
function fitFrames(frames,{minSpan,maxSpan,maxSigma},closing){
 if(!frames.length)return null;
 const t=frames.at(-1).t,fs=frames.filter(f=>t-f.t<=maxSpan+1e-8),samples=[],by=new Map(),origins=new Map();
 let side=null,previous=-Infinity;
 for(const f of fs){
  if(!Number.isFinite(f.t)||f.t<=previous)return null;previous=f.t;
  const raw=f.rayEvidence??[];
  if(raw.length>2||raw.some(r=>!valid(r))||new Set(raw.map(r=>r.camera)).size!==raw.length)return null;
  for(const p of raw){
   if(side!==null&&p.side!==side)return null;side=p.side;
   const time=closing&&Math.abs(p.capturedAt-f.t)<.01?p.capturedAt:f.t;
   const r=ray(p),q={t:time,r};samples.push(q);
   const prior=origins.get(r.camera);if(prior&&norm(prior.map((x,i)=>x-r.origin[i]))>1e-6)return null;origins.set(r.camera,r.origin);
   const times=by.get(r.camera)??[];times.push(f.t);by.set(r.camera,times);
  }
 }
 if(by.size!==2||samples.length<(closing?10:12)||!fs.at(-1).rayEvidence?.length)return null;
 const [o1,o2]=[...origins.values()];if(norm(o1.map((x,i)=>x-o2[i]))<.05)return null;
 const [a,b]=[...by.values()];if(Math.min(a.length,b.length)<(closing?3:5))return null;
 if(Math.min(a.at(-1),b.at(-1))-Math.max(a[0],b[0])<(closing?.039:.06)||t-Math.min(a[0],b[0])<minSpan)return null;
 if(t-Math.min(a.at(-1),b.at(-1))>(closing?.125:.035))return null;
 const times=fs.filter(f=>f.rayEvidence?.length).map(f=>f.t);
 if(times.some((v,i)=>i&&v-times[i-1]>.045))return null;
 let fit=solve(samples,t);if(!fit)return null;
 fit=solve(samples,t,fit.x);if(!fit)return null;
 const {x,P}=fit;
 if(!inCourt(x)||norm(x.slice(3))>45)return null;
 const residual=[];
 for(const {t:time,r} of samples){
  const dt=time-t,p=x.slice(0,3).map((v,i)=>v+dt*x[i+3]+.5*dt*dt*G[i]);
  if(!inCourt(p))return null;
  const d=p.map((v,i)=>v-r.origin[i]),z=dot(d,r.direction);if(z<=0)return null;
  residual.push(norm(d.map((v,i)=>v-z*r.direction[i]))/Math.max(.004,z*r.angularSigma));
 }
 const chi=residual.reduce((s,v)=>s+v*v,0)/Math.max(1,2*samples.length-6);
 if(chi>3||Math.max(...residual)>4)return null;
 // Inflate for unmodelled correlation and acceleration. Position floor is
 // deliberately nonzero even for perfect synthetic rays.
 const scale=2*Math.max(1,chi),cov=P.map((r,i)=>r.map((v,j)=>scale*(v+P[j][i])/2+(i===j?(i<3?.0025:1):0)));
 const sigma=Math.sqrt(Math.max(...cov.slice(0,3).map(r=>r.slice(0,3).reduce((s,v)=>s+Math.abs(v),0))));
 if(!Number.isFinite(sigma)||sigma>maxSigma)return null;
 return {x,P:cov,t,sigma,rayCount:samples.length,span:t-times[0],chi,confirmed:false};
}

 // Reacquire from the longest valid recent uninterrupted segment after a
 // discontinuity. Never join it to the old identity or confirm a contact.
function fitRecentTemporal(frames,options={}){
 const full=fitTemporal(frames,options);if(full)return full;
 const t=frames.at(-1)?.t,minSpan=Math.max(.12,options.minSpan??.10);
 if(!Number.isFinite(t)||!frames.at(-1)?.rayEvidence?.length||frames.some((f,i)=>!Number.isFinite(f.t)||(i&&f.t<=frames[i-1].t)))return null;
 const recent=frames.filter(f=>t-f.t<=(options.maxSpan??.28)+1e-8);
 for(let i=1;i<recent.length-1;i++){
  if(t-recent[i+1].t<minSpan-1e-8)break;
  // Overlapping fits are a stability check, not independent evidence.
  const a=fitTemporal(recent.slice(i),{...options,minSpan}),b=a&&fitTemporal(recent.slice(i+1),{...options,minSpan});
  if(a&&b&&norm(a.x.slice(0,3).map((v,j)=>v-b.x[j]))<=.12&&norm(a.x.slice(3).map((v,j)=>v-b.x[j+3]))<=3)
   return {...a,reacquired:true,discardedFrames:i};
 }
 return null;
}
module.exports={fitTemporal,fitRecentTemporal,fitClosingRays};
