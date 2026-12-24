'use strict';
// Causal shadow gate: prior measured MHT hypotheses only. Never fabricate rays.
function gate(rays,t,history,{high=.5,low=.1,maxAge=.10,maxSigma=.35,acquire=false}={}){
 const a=history.at(-1),b=history.at(-2);let p=null;
 if(a&&b&&a.observed&&b.observed&&a.trackId===b.trackId&&a.sigma<=maxSigma&&b.sigma<=maxSigma&&t>a.t&&t-a.t<=maxAge&&a.t>b.t&&a.t-b.t<=maxAge){const v=a.xyz.map((x,j)=>(x-b.xyz[j])/(a.t-b.t));if(Math.hypot(...v)<=45)p=a.xyz.map((x,j)=>x+v[j]*(t-a.t)-(j===2?4.905*(t-a.t)**2:0));}
 const supported=new Set();if(acquire&&!p){const {uniqueStereo}=require("../../engine/vision/ray-flight");for(let i=0;i<rays.length;i++)for(let j=i+1;j<rays.length;j++){const a=rays[i],b=rays[j];if(a.camera===b.camera||a.side!==b.side||Math.min(a.probability,b.probability)<low||Math.max(a.probability,b.probability)<.3)continue;const q=uniqueStereo([a,b]);if(q&&q.sigma<=maxSigma){supported.add(a.observationId);supported.add(b.observationId);}}}
 let rescued=0;const kept=rays.filter(r=>{if(r.probability>=high)return true;if(supported.has(r.observationId)){rescued++;return true;}if(!p||r.probability<low)return false;const target=[p[1]-10,p[0]-5,p[2]],d=target.map((x,j)=>x-r.origin[j]),n=Math.hypot(...d);if(n<.1)return false;const cosine=d.reduce((s,x,j)=>s+x*r.direction[j],0)/n;const ok=cosine>=Math.cos(Math.min(.12,.025+2*a.sigma/n));rescued+=+ok;return ok;});return {kept,rescued,forecast:!!p};
}
module.exports={gate};
