'use strict';
// Research tracking only: state in canonical court coordinates x=width,
// y=length, z=height. A single measured ray constrains transverse position,
// not depth. No result from this module is a verified contact or FIP witness.
const {triangulate}=require('./tracker');
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),add=(a,b)=>a.map((x,i)=>x+b[i]),sub=(a,b)=>a.map((x,i)=>x-b[i]),mul=(a,k)=>a.map(x=>x*k),norm=a=>Math.hypot(...a);
const unit=a=>mul(a,1/norm(a)),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const zeros=(n,m)=>Array.from({length:n},()=>Array(m).fill(0));
const eye=n=>Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>+(i===j)));
const transpose=A=>A[0].map((_,j)=>A.map(r=>r[j]));
const mm=(A,B)=>A.map(r=>transpose(B).map(c=>dot(r,c)));
const mv=(A,v)=>A.map(r=>dot(r,v));
const plus=(A,B)=>A.map((r,i)=>add(r,B[i]));
const sym=A=>A.map((r,i)=>r.map((v,j)=>(v+A[j][i])/2));
const G=[0,0,-9.81];
const canonical=p=>[p[1]+5,p[0]+10,p[2]],direction=d=>[d[1],d[0],d[2]];
function valid(r){return r&&typeof r.camera==='string'&&r.camera&&[r.origin,r.direction].every(v=>Array.isArray(v)&&v.length===3&&v.every(Number.isFinite))&&norm(r.direction)>1e-8&&Number.isFinite(r.angularSigma)&&r.angularSigma>0&&(r.side===1||r.side===-1||r.side===0);}
function ray(r){return {...r,origin:canonical(r.origin),direction:unit(direction(r.direction))};}
function inCourt(p){return p[0]>=-.2&&p[0]<=10.2&&p[1]>=-.2&&p[1]<=20.2&&p[2]>=-.05&&p[2]<=7;}
function uniqueStereo(rays,{allowOutside=false,onReject}={}){
 const candidates=[];
 for(let i=0;i<rays.length;i++)for(let j=i+1;j<rays.length;j++){
  const a=rays[i],b=rays[j];if(a.side!==b.side)continue;
  const q=triangulate([a,b],{allowOutside,onReject});if(!q||(a.side!==0&&Math.sign(q.position[0])!==a.side))continue;
  const p=canonical(q.position);if(allowOutside?p[0]>=-3&&p[0]<=13&&p[1]>=-3&&p[1]<=23&&p[2]>=-.05&&p[2]<=9:inCourt(p))candidates.push({xyz:p,sigma:q.sigma,rays:[a,b]});
 }
 // Do not choose among competing candidate pairs here.
 return candidates.length===1?candidates[0]:null;
}
function predict(s,dt,accelNoise){
 const F=eye(6);for(let i=0;i<3;i++)F[i][i+3]=dt;
 const x=mv(F,s.x);for(let i=0;i<3;i++){x[i]+=.5*G[i]*dt*dt;x[i+3]+=G[i]*dt;}
 const Q=zeros(6,6),q=accelNoise**2;
 // Continuous white acceleration noise: covariance accumulation is invariant
 // to splitting the same time interval into smaller camera frame steps.
 for(let i=0;i<3;i++){Q[i][i]=q*dt**3/3;Q[i][i+3]=Q[i+3][i]=q*dt**2/2;Q[i+3][i+3]=q*dt;}
 return {...s,x,P:sym(plus(mm(mm(F,s.P),transpose(F)),Q))};
}
function tangentUpdate(s,r,gate=9.21){
 const d=r.direction,delta=sub(s.x.slice(0,3),r.origin),depth=dot(delta,d);
 if(depth<=.045)return null;
 const e=unit(cross(d,Math.abs(d[2])<.9?[0,0,1]:[0,1,0])),f=cross(d,e);
 const H=[e.concat([0,0,0]),f.concat([0,0,0])],z=[dot(e,r.origin),dot(f,r.origin)];
 const residual=sub(z,mv(H,s.x)),variance=Math.max(.003,depth*r.angularSigma)**2;
 const R=[[variance,0],[0,variance]],PH=mm(s.P,transpose(H)),S=plus(mm(H,PH),R);
 const den=S[0][0]*S[1][1]-S[0][1]*S[1][0];if(!(den>1e-16))return null;
 const inv=[[S[1][1]/den,-S[0][1]/den],[-S[1][0]/den,S[0][0]/den]];
 const nis=dot(residual,mv(inv,residual));if(nis>gate)return null;
 const K=mm(PH,inv),x=add(s.x,mv(K,residual)),KH=mm(K,H);
 const A=eye(6).map((row,i)=>sub(row,KH[i]));
 // Joseph covariance update avoids negative variance due to cancellation.
 const P=sym(plus(mm(mm(A,s.P),transpose(A)),mm(mm(K,R),transpose(K))));
 return {...s,x,P,nis,innovationLogDet:Math.log(den)};
}
function uncertainty(s,r=null){
 const P=s.P.slice(0,3).map(row=>row.slice(0,3));
 // Conservative upper bound on the largest principal position sigma.
 const maxSigma=Math.sqrt(Math.max(0,...P.map(row=>row.reduce((a,x)=>a+Math.abs(x),0))));
 const d=r?.direction,depthSigma=d?Math.sqrt(Math.max(0,dot(d,mv(P,d)))):null;
 return {covariance:P,maxSigma,depthSigma};
}
function createRayFlightTracker({maxStereoAge=.18,maxGap=.12,maxSigma=.45,accelNoise=3,monoEnabled=true,monoNoiseScale=1.5}={}){
 let state=null,seed=null,last=-Infinity,serial=0;
 function result(t,kind,r=null){
  if(!state)return {t,status:kind,observed:false,stereoObserved:false,confirmed:false};
  const u=uncertainty(state,r);
  return {t,status:kind,trackId:state.id,xyz:state.x.slice(0,3),velocity:state.x.slice(3),...u,
    stereoAge:t-state.stereoT,measurementAge:t-state.measurementT,
    observed:kind==='stereo',stereoObserved:kind==='stereo',rayObserved:kind==='mono',
    predicted:kind==='coast',modelAssisted:kind!=='stereo',confirmed:false,identityCertified:false};
 }
 function start(t,q){
  // Two time-separated stereo fixes establish velocity. Neither a single
  // ray nor a prior forecast can initialize a spatial track.
  if(!seed){seed={t,...q};return result(t,'seeding');}
  const dt=t-seed.t;
  if(dt<=0||dt>.10){seed={t,...q};return result(t,'seeding');}
  const v=add(mul(sub(q.xyz,seed.xyz),1/dt),mul(G,.5*dt));
  if(norm(v)>45){seed={t,...q};return result(t,'seeding');}
  // Conservative initial position/velocity covariance. Depth uncertainty
  // must not be smaller than the stereo engine's reported sigma.
  const sp=Math.max(.012,q.sigma),sv=Math.max(1.0,Math.hypot(sp,seed.sigma)/dt);
  const P=zeros(6,6);for(let i=0;i<3;i++){P[i][i]=sp**2;P[i+3][i+3]=sv**2;P[i][i+3]=P[i+3][i]=sp**2/dt;P[i+3][i+3]+=sp**2/dt**2;}
  state={id:++serial,x:q.xyz.concat(v),P,stereoT:t,measurementT:t};seed=null;
  return result(t,'stereo');
 }
 function step(f){
  const t=f.t;if(!Number.isFinite(t)||t<=last)throw Error('nonmonotonic ray clock');
  const dt=t-last;last=t;
  const raw=f.rayEvidence??[];
  if(!Array.isArray(raw)||raw.length>8||raw.some(r=>!valid(r)))throw Error('invalid rays');
  const q=uniqueStereo(raw);
  if(state&&(dt>maxGap+1e-8||t-state.stereoT>maxStereoAge+1e-8||t-state.measurementT>maxGap+1e-8)){state=null;seed=null;}
  if(!state)return q?start(t,q):result(t,'uninitialized');
  const prior=predict(state,dt,accelNoise);
  if(q){
   // Test both rays against a single prior, then assimilate each actual ray.
   // A discontinuity can be a hit or a wrong association: reseed rather
   // than silently change velocity or declare a contact.
   const a=ray(q.rays[0]),b=ray(q.rays[1]);
   const u=tangentUpdate(prior,a),w=tangentUpdate(prior,b);
   const v=u&&w?tangentUpdate(u,b):null;
   if(!v||!inCourt(v.x)||norm(v.x.slice(3))>45||norm(sub(v.x.slice(0,3),q.xyz))>Math.max(.15,3*q.sigma)){
    state=null;seed=null;return start(t,q);
   }
   state={...v,stereoT:t,measurementT:t};return result(t,'stereo');
  }
  // Reject ambiguous detections, including multiple rays from one camera.
  // Never pick a ray because its depth happens to agree with the forecast.
  const r=raw.length===1?ray(raw[0]):null;
  const mono=monoEnabled&&r?tangentUpdate(prior,{...r,angularSigma:r.angularSigma*monoNoiseScale}):null;
  if(mono&&inCourt(mono.x)&&(r.side===0||Math.sign(mono.x[1]-10)===r.side||Math.abs(mono.x[1]-10)<.12)&&norm(mono.x.slice(3))<=45&&uncertainty(mono,r).maxSigma<=maxSigma){
   state={...mono,measurementT:t};return result(t,'mono',r);
  }
  if(inCourt(prior.x)&&uncertainty(prior).maxSigma<=maxSigma){
   state=prior;return result(t,'coast',r);
  }
  state=null;seed=null;return result(t,'uncertain');
 }
 return {step};
}
module.exports={createRayFlightTracker,uniqueStereo,predict,tangentUpdate,uncertainty,ray,valid,inCourt};
