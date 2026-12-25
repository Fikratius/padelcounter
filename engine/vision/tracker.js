function triangulate(rays,{maxGap=.12,minAngle=.015,maxSigma=.35,allowOutside=false,onReject}={}){
 const reject=reason=>{onReject?.(reason);return null;};
 const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),sub=(a,b)=>a.map((x,i)=>x-b[i]),add=(a,b)=>a.map((x,i)=>x+b[i]),mul=(a,k)=>a.map(x=>x*k),norm=a=>Math.hypot(...a);
 if(!Array.isArray(rays)||rays.length!==2||rays[0].camera===rays[1].camera||rays.some(r=>!r.camera||!Array.isArray(r.origin)||!Array.isArray(r.direction)||r.origin.length!==3||r.direction.length!==3||![...r.origin,...r.direction,r.angularSigma].every(Number.isFinite)||r.angularSigma<=0||norm(r.direction)<1e-8))return reject("invalid_rays");
 const [a,b]=rays,u=mul(a.direction,1/norm(a.direction)),v=mul(b.direction,1/norm(b.direction)),w=sub(a.origin,b.origin),c=dot(u,v),den=1-c*c;
 if(den<minAngle**2)return reject("small_angle");
 const s=(c*dot(v,w)-dot(u,w))/den,t=(dot(v,w)-c*dot(u,w))/den;
 if(s<=0||t<=0)return reject("behind_camera");
 const p=add(a.origin,mul(u,s)),q=add(b.origin,mul(v,t)),gap=norm(sub(p,q)),position=mul(add(p,q),.5);
 const sigma=Math.hypot(s*a.angularSigma,t*b.angularSigma,gap/2)/Math.sqrt(den);
 if(gap>maxGap)return reject("ray_gap");
 if(sigma>maxSigma)return reject("uncertainty");
 if(Math.abs(position[0])>(allowOutside?13:10.2)||Math.abs(position[1])>(allowOutside?8:5.2)||position[2]<-.05||position[2]>12)return reject("outside_bounds");
 return {position,sigma,gap,angle:Math.asin(Math.sqrt(den)),cameras:[a.camera,b.camera]};
}

function createTracker({maxGap=.12,maxSpeed=45,maxSigma=.35}={}){
 let state=null,serial=0,last=-Infinity;
 return {step(t,candidates){
  if(!Number.isFinite(t)||t<=last)throw Error("Non-monotonic tracker time");last=t;
  if(!Array.isArray(candidates))throw Error("Candidates must be an array");
  const valid=candidates.filter(c=>Array.isArray(c.position)&&c.position.length===3&&c.position.every(Number.isFinite)&&Number.isFinite(c.sigma)&&c.sigma>0&&c.sigma<=maxSigma);
  if(state&&t-state.t>maxGap)state=null;
  const dt=state?t-state.t:0;
  const ranked=valid.map(c=>({c,d:state?Math.hypot(...c.position.map((x,i)=>x-state.position[i])):0})).filter(x=>!state||x.d<=maxSpeed*dt+3*Math.hypot(state.sigma,x.c.sigma)).sort((a,b)=>a.d-b.d);
  if(!ranked.length||ranked.length>1)return {t,status:ranked.length?"ambiguous":"unobserved",observed:false,trackId:state?.trackId??null};
  const c=ranked[0].c,old=state;
  state={t,trackId:old?.trackId??"track-"+(++serial),position:c.position.slice(),sigma:c.sigma,velocity:old?c.position.map((x,i)=>(x-old.position[i])/dt):null};
  return {...state,status:"observed",observed:true,cameras:c.cameras??[]};
 }};
}
module.exports={triangulate,createTracker};
