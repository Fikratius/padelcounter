'use strict';
// Research: jointly fit two ballistic arcs directly to original camera rays.
// The glass plane is a constraint, never an observed contact or a score.
const {ray,valid}=require('./ray-flight');
const G=9.81,R=.0325,T=.1;
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),sub=(a,b)=>a.map((x,i)=>x-b[i]),norm=a=>Math.hypot(...a);
const walls=[{id:'back0',axis:1,p:R,sign:1},{id:'back20',axis:1,p:20-R,sign:-1},{id:'side0',axis:0,p:R,sign:1},{id:'side10',axis:0,p:10-R,sign:-1}];
function inv(A){
 const n=A.length,M=A.map((r,i)=>[...r,...Array.from({length:n},(_,j)=>+(i===j))]);
 for(let k=0;k<n;k++){
  let j=k;for(let i=k+1;i<n;i++)if(Math.abs(M[i][k])>Math.abs(M[j][k]))j=i;
  if(Math.abs(M[j][k])<1e-10)return null;
  [M[k],M[j]]=[M[j],M[k]];const q=M[k][k];M[k]=M[k].map(x=>x/q);
  for(let i=0;i<n;i++)if(i!==k){const v=M[i][k];M[i]=M[i].map((x,j)=>x-v*M[k][j]);}
 }
 return M.map(r=>r.slice(n));
}
function solve(samples,t,wall=null,kink=true){
 const axes=[0,1,2].filter(j=>j!==wall?.axis),n=axes.length+(kink?6:3),fixed=[0,0,0];if(wall)fixed[wall.axis]=wall.p;
 function model(s){
  const dt=s.t-t,base=fixed.slice();base[2]-=.5*G*dt*dt;
  const H=Array.from({length:3},(_,j)=>[...axes.map(a=>+(a===j)),...Array.from({length:kink?6:3},(_,i)=>+(i%3===j&&(!kink||Math.floor(i/3)===s.arc))*dt/T)]);
  return {base,H};
 }
 let x=null,P=null;
 for(let iter=0;iter<3;iter++){
  const A=Array.from({length:n},()=>Array(n).fill(0)),B=Array(n).fill(0);
  for(const s of samples){
   const {base,H}=model(s),d=s.r.direction,O=s.r.origin;
   const predicted=x?base.map((v,j)=>v+dot(H[j],x)):null;
   const depth=predicted?dot(sub(predicted,O),d):7;if(depth<=.045)return null;
   const w=1/Math.max(.003,depth*s.r.angularSigma)**2;
   for(let i=0;i<3;i++){
    const h=d.map((v,j)=>+(i===j)-d[i]*v),v=Array.from({length:n},(_,j)=>dot(h,H.map(r=>r[j]))),y=dot(h,sub(O,base));
    for(let j=0;j<n;j++){B[j]+=w*v[j]*y;for(let k=0;k<n;k++)A[j][k]+=w*v[j]*v[k];}
   }
  }
  P=inv(A);if(!P)return null;x=P.map(r=>dot(r,B));if(!x.every(Number.isFinite))return null;
 }
 const position=fixed.map((v,j)=>axes.includes(j)?x[axes.indexOf(j)]:v),velocity=[x.slice(axes.length,axes.length+3).map(v=>v/T),x.slice(kink?axes.length+3:axes.length).map(v=>v/T)];
 const residual=[],points=[];
 for(const s of samples){
  const {base,H}=model(s),p=base.map((v,j)=>v+dot(H[j],x)),d=s.r.direction,delta=sub(p,s.r.origin),depth=dot(delta,d);if(depth<=.045)return null;
  residual.push(norm(delta.map((v,i)=>v-depth*d[i]))/Math.max(.003,depth*s.r.angularSigma));points.push(p);
 }
 const cost=residual.reduce((a,b)=>a+b*b,0),chi=cost/Math.max(1,2*samples.length-n);
 const sigma=Math.sqrt(Math.max(0,...P.slice(0,axes.length).map(r=>r.slice(0,axes.length).reduce((a,v)=>a+Math.abs(v),0)))*2*Math.max(1,chi)+.0025);
 const velocitySigma=velocity.map((_,arc)=>{
  const i=axes.length+(kink?3*arc:0);
  return Math.sqrt(Math.max(0,...P.slice(i,i+3).map(row=>row.slice(i,i+3).reduce((a,v)=>a+Math.abs(v),0)))*2*Math.max(1,chi)/T**2+1);
 });
 // Covariance of a fitted position at any time on the selected arc.
 function positionSigma(time,arc=0){
  const {H}=model({t:time,arc}),M=H.map(a=>H.map(b=>a.reduce((s,v,i)=>s+v*dot(P[i],b),0)));
  return Math.sqrt(Math.max(0,...M.map(row=>row.reduce((s,v)=>s+Math.abs(v),0)))*2*Math.max(1,chi)+.0025);
 }
 return {position,velocity,velocitySigma,cost,chi,sigma,peak:Math.max(...residual),points,positionSigma};
}
function collect(pre,post){
 const samples=[],origins=new Map();let last=-Infinity,side=null;
 for(const [arc,fs] of [pre,post].entries()){
  if(fs.length<5||fs.at(-1).t-fs[0].t<.06-1e-8||fs.at(-1).t-fs[0].t>.25)return null;
  for(let i=0;i<fs.length;i++){
   const f=fs[i],raw=f.rayEvidence??[];
   if(!Number.isFinite(f.t)||f.t<=last||(i&&f.t-last>.05+1e-8)||raw.length<1||raw.length>2||raw.some(r=>!valid(r))||new Set(raw.map(r=>r.camera)).size!==raw.length)return null;
   last=f.t;
   for(const q of raw){
    if(q.side===0||(side!==null&&q.side!==side))return null;side=q.side;
    const r=ray(q),old=origins.get(r.camera);
    if(old&&norm(sub(old,r.origin))>1e-6)return null;origins.set(r.camera,r.origin);samples.push({t:f.t,arc,r});
   }
  }
 }
 if(origins.size!==2||norm(sub(...origins.values()))<.05||samples.length<12)return null;
 return samples;
}
function glassZone(p,w){
 const [x,y,z]=p;if(x<.01||x>9.99||y<.01||y>19.99||z<R||z>3-R)return false;
 if(w.axis===1)return true;
 const corner=Math.min(y,20-y);return corner<=2?true:corner<=4&&z<=2-R;
}
function physical(f,w){
 const p=f.position,[a,b]=f.velocity,normal=w.axis;
 if(!glassZone(p,w)||a[normal]*w.sign>=-2||b[normal]*w.sign<=.5||-b[normal]/a[normal]<.15||-b[normal]/a[normal]>1.05||norm(a)>45||norm(b)>45)return false;
 if(a.some((v,i)=>i!==normal&&Math.abs(v-b[i])>5))return false;
 return f.points.every(([x,y,z])=>x>=-.04&&x<=10.04&&y>=-.04&&y<=20.04&&z>=0&&z<=7);
}
function fitGlassRays(pre,post,{maxGap=.24,minGap=.025,step=.005,maxSigma=.25,maxTimeSpan=.10,minDelta=20}={}){
 const lo=pre.at(-1)?.t,hi=post[0]?.t;
 if(!(hi-lo>=minGap-1e-8&&hi-lo<=maxGap+1e-8))return {status:'gap'};
 const samples=collect(pre,post);if(!samples)return {status:'support'};
 const free=solve(samples,(lo+hi)/2,null,false);
 if(!free)return {status:'free_unresolved'};
 const candidates=[],n=Math.ceil((hi-lo)/step);let interior=Infinity,unconstrained=[];
 for(let i=0;i<=n;i++){
  const t=lo+(hi-lo)*i/n,u=solve(samples,t);
  if(u){interior=Math.min(interior,u.cost);unconstrained.push(u);}
  for(const w of walls){
   const f=solve(samples,t,w);
   if(f&&f.chi<=3&&f.peak<=5&&f.sigma<=maxSigma&&physical(f,w))candidates.push({...f,t,wall:w.id});
  }
 }
 if(!candidates.length)return {status:'geometry',freeCost:free.cost};
 candidates.sort((a,b)=>a.cost-b.cost);
 const a=candidates[0],delta=free.cost-a.cost;
 if(delta<minDelta)return {status:'free_flight',delta};
 if(interior<a.cost-12)return {status:'alternative_kink',delta};
 const near=candidates.filter(b=>b.cost<=a.cost+6);
 if(near.some(b=>b.wall!==a.wall||norm(sub(a.position,b.position))>.30)||Math.max(...near.map(b=>b.t))-Math.min(...near.map(b=>b.t))>maxTimeSpan)return {status:'ambiguous',delta};
 return {status:'hypothesis',kind:'glass',surface:a.wall,t:a.t,xyz:a.position,sigma:a.sigma,preVelocity:a.velocity[0],postVelocity:a.velocity[1],velocitySigma:a.velocitySigma,timeInterval:[Math.min(...near.map(b=>b.t)),Math.max(...near.map(b=>b.t))],cost:a.cost,freeCost:free.cost,delta,rayCount:samples.length,observed:false,confirmed:false,identityCertified:false};
}
// Offline advisory gap scanner. Availability is the last measured post-arc
// frame, never the inferred impact time. Never feed into contacts or FIP.
function scanGlassRays(frames,{minGap=.08,maxGap=.24,arcSpan=.20,...fitOptions}={}){
 if(!Array.isArray(frames)||![minGap,maxGap,arcSpan].every(Number.isFinite)||minGap<.025||maxGap> .24||minGap>maxGap||arcSpan<.06||arcSpan>.25)throw Error('invalid glass research window');
 if(frames.some((f,i)=>!Number.isFinite(f.t)||(i&&f.t<=frames[i-1].t)))throw Error('nonmonotonic glass clock');
 const fs=frames.filter(f=>f.rayEvidence?.length),events=[],status={};
 for(let k=1;k<fs.length;k++){
  const lo=fs[k-1].t,hi=fs[k].t,gap=hi-lo;
  if(gap<minGap-1e-8||gap>maxGap+1e-8)continue;
  let left=k-1,right=k;while(left>0&&lo-fs[left-1].t<=arcSpan+1e-8)left--;while(right+1<fs.length&&fs[right+1].t-hi<=arcSpan+1e-8)right++;
  const pre=fs.slice(left,k),post=fs.slice(k,right+1);
  const o=fitGlassRays(pre,post,{...fitOptions,minGap,maxGap});status[o.status]=(status[o.status]??0)+1;
  if(o.status==='hypothesis')events.push({...o,readyAt:post.at(-1).t});
 }
 return {events,status,confirmed:false,identityCertified:false};
}
module.exports={fitGlassRays,scanGlassRays,solve,glassZone,physical,walls};
