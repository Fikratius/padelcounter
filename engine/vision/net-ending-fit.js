'use strict';
// Local net-plane hypothesis using measured bearings, including mono.
// A successful fit is not a verified point. No court-side winner labels used.
const {solve}=require('./glass-ray-fit'),{ray,valid}=require('./ray-flight');
const norm=x=>Math.hypot(...x),sub=(a,b)=>a.map((x,j)=>x-b[j]),dot=(a,b)=>a.reduce((s,x,j)=>s+x*b[j],0);
const R=.0325;
function position(f,t,u,arc){const d=u-t;return f.position.map((x,j)=>x+d*f.velocity[arc][j]-(j===2?4.905*d*d:0));}
function residual(f,t,samples){
 if(!f||!samples.length)return Infinity;
 return Math.sqrt(samples.reduce((sum,s)=>{
  const d=sub(position(f,t,s.t,s.arc),s.r.origin),z=dot(d,s.r.direction);
  return sum+(z<=.045?Infinity:(norm(d.map((x,j)=>x-z*s.r.direction[j]))/Math.max(.003,z*s.r.angularSigma))**2);
 },0)/samples.length);
}
function fitNetEnding(rows){
 const counts={};
 const reject=reason=>{counts[reason]=(counts[reason]??0)+1;};
 const fs=rows.filter(q=>q.rs?.length&&q.rs.length<=2&&q.rs.every(valid)&&new Set(q.rs.map(r=>r.camera)).size===q.rs.length);
 const hypotheses=[];
 for(let k=1;k<fs.length;k++){
  const a=fs[k-1],b=fs[k],gap=b.t-a.t;
  if(gap<=0||gap>.42)continue;
  const s=a.rs[0].side;
  if(![-1,1].includes(s)||b.rs.some(r=>r.side!==s))continue;
  const pre=fs.slice(0,k).filter(q=>a.t-q.t<=.22+1e-8),post=fs.slice(k).filter(q=>q.t-b.t<=.25+1e-8);
  if([pre,post].some(p=>p.length<5||p.at(-1).t-p[0].t<.06-1e-8||p.some((q,i)=>q.rs.some(r=>r.side!==s)||i&&q.t-p[i-1].t>.085))) {reject('arc_support');continue;}
  const samples=[pre,post].flatMap((a,arc)=>a.flatMap((f,i)=>f.rs.map(r=>({t:f.t,arc,r:ray(r),test:i%4===0}))));
  const train=samples.filter(q=>!q.test),test=samples.filter(q=>q.test),plane={axis:1,p:10+s*R};
  const mid=(a.t+b.t)/2,free=solve(train,mid,null,false),freeRms=residual(free,mid,test);
  if(free&&free.chi<=1.5&&freeRms<=2){reject('free_flight');continue;}
  const m=Math.max(1,Math.ceil(gap/.01));let best=null;
  for(let i=0;i<=m;i++){
   const t=a.t+gap*i/m,f=solve(train,t,plane,true);
   if(!f||f.sigma>.3||f.chi>3||f.peak>5)continue;
   const [u,v]=f.velocity,p=f.position;
   // Net can arrest most of the inward velocity, not just reflect it.
   if(-s*u[1]<2||s*v[1]<-.1||s*v[1]>Math.abs(u[1])*.8||norm(u)>40||norm(v)>20||p[2]<R||p[2]>.90||p[0]<R||p[0]>10-R)continue;
   if(f.points.some(p=>p[2]<-.04||p[0]<-.05||p[0]>10.05||s*(p[1]-10)<-.03))continue;
   const kink=solve(train,t,null,true);
   if(kink&&kink.cost<f.cost-12||free&&free.cost-f.cost<15)continue;
   const rms=residual(f,t,test);
   if(!finite(rms)||rms>3.5||!finite(freeRms)||freeRms<rms*1.35)continue;
   const last=post.at(-1).t,lp=position(f,t,last,1),sigma=f.positionSigma(last,1);
   // Measured late rays support a descending arc. Predicted floor is
   // kept separately: extrapolation alone cannot establish closure.
   if(lp[2]>.65||v[2]-9.81*(last-t)>=-.5||sigma>.35)continue;
   const floorDt=(v[2]+Math.sqrt(v[2]**2+19.62*(p[2]-R)))/9.81,ft=t+floorDt,fp=position(f,t,ft,1);
   if(ft<last-.06||ft>last+.45||s*(fp[1]-10)<R-.01||fp[0]<R||fp[0]>10-R)continue;
   const q={t,xyz:p,side:s,preVelocity:u,postVelocity:v,trainChi:f.chi,testRms:rms,freeRms,sigma:f.sigma,lastObserved:last,lastObservedFit:lp,projectedFloor:{t:ft,xyz:fp,observed:false},conditionalWinnerSide:-s,readyAt:Math.max(...pre.concat(post).map(f=>f.readyAt??f.t)),supportFrames:pre.length+post.length,monoFrames:pre.concat(post).filter(f=>f.rs.length===1).length,observedFloor:false,confirmed:false,scoreEligible:false,cost:f.cost};
   if(!best||q.cost<best.cost)best=q;
  }
  if(best)hypotheses.push(best);else reject('no_supported_net_drop');
 }
 const kept=[];
 for(const q of hypotheses.sort((a,b)=>a.cost-b.cost))if(!kept.some(p=>Math.abs(p.t-q.t)<.18))kept.push(q);
 return {counts,hypotheses:kept.sort((a,b)=>a.t-b.t),scoreEligible:false};
}
const finite=Number.isFinite;
module.exports={fitNetEnding};
