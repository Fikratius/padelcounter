'use strict';
// Moment-preserving one-dimensional Gaussian mixture along a measured ray.
// Use the entire 6D covariance, including position/velocity correlation.
const {ray,inCourt,uncertainty}=require('./ray-flight');
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=a=>Math.hypot(...a);
function splitDepth(s,raw,t,{fraction=.70,minSigma=.055,maxSigma=.65}={}){
 const r=ray(raw),h=r.direction.concat([0,0,0]),v=s.P.map(row=>dot(row,h)),variance=dot(h,v);
 if(!Number.isFinite(variance)||variance<minSigma**2)return [s];
 const P=s.P.map((row,i)=>row.map((x,j)=>x-fraction*v[i]*v[j]/variance));
 const d=Math.sqrt(3*fraction/variance);
 const out=[[-d,1/6,'near'],[0,2/3,'mid'],[d,1/6,'far']].map(([a,w,label])=>({...s,x:s.x.map((x,i)=>x+a*v[i]),P:P.map(row=>row.slice()),logWeight:s.logWeight+Math.log(w),depthFamily:label,depthSplitT:t}));
 // Do not truncate a Gaussian at the court and then pretend its original
 // moments survived. If the quadrature is infeasible retain the parent.
 if(out.some(q=>!inCourt(q.x)||norm(q.x.slice(3))>45||uncertainty(q).maxSigma>maxSigma||dot(q.x.slice(0,3).map((x,i)=>x-r.origin[i]),r.direction)<=.045))return [s];
 return out;
}
function mixtureSummary(ss,raw){
 if(!ss.length)return null;
 const weights=ss.map(s=>Math.exp(s.logWeight)),z=weights.reduce((a,b)=>a+b,0),w=weights.map(x=>x/z);
 const center=[0,1,2].map(j=>ss.reduce((a,s,i)=>a+w[i]*s.x[j],0));
 const cov=Array.from({length:3},(_,j)=>Array.from({length:3},(_,k)=>ss.reduce((a,s,i)=>a+w[i]*(s.P[j][k]+(s.x[j]-center[j])*(s.x[k]-center[k])),0)));
 const maxSigma=Math.sqrt(Math.max(...cov.map(row=>row.reduce((a,b)=>a+Math.abs(b),0))));
 const r=raw.length===1?ray(raw[0]):null;
 const depths=r?ss.map(s=>dot(s.x.slice(0,3).map((x,i)=>x-r.origin[i]),r.direction)):null;
 const depthSigma=r?Math.sqrt(Math.max(0,dot(r.direction,cov.map(row=>dot(row,r.direction))))):null;
 const active=ss.filter((s,i)=>w[i]>=.05);
 const spread=Math.max(0,...active.flatMap(a=>active.map(b=>norm(a.x.slice(0,3).map((x,i)=>x-b.x[i])))));
 return {count:ss.length,families:[...new Set(ss.map(s=>s.depthFamily??'unsplit'))],maxSigma,depthSigma,spread,depthRange:depths?[Math.min(...depths),Math.max(...depths)]:null,weights:w,center,covariance:cov};
}
module.exports={splitDepth,mixtureSummary};