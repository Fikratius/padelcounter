'use strict';
// Research-only local model. A ray is never a measured depth, and a
// projected floor never becomes a floor witness. Keep result advisory.
const {solve}=require('./glass-ray-fit'),{ray,valid}=require('./ray-flight');
const norm=a=>Math.hypot(...a),sub=(a,b)=>a.map((x,j)=>x-b[j]),dot=(a,b)=>a.reduce((s,x,j)=>s+x*b[j],0),R=.0325;
const pos=(f,t,u,arc)=>f.position.map((p,j)=>p+(u-t)*f.velocity[arc][j]-(j===2?4.905*(u-t)**2:0));
function error(f,t,q){
 if(!f)return Infinity;
 const d=sub(pos(f,t,q.t,q.arc),q.r.origin),z=dot(d,q.r.direction);
 return z>.045?norm(d.map((x,j)=>x-z*q.r.direction[j]))/Math.max(.003,z*q.r.angularSigma):Infinity;
}
function fitMonoNetDrop(rows){
 const counts={},reject=k=>{counts[k]=(counts[k]??0)+1;},candidates=[];
 const fs=rows.filter(q=>q.rs?.length&&q.rs.length<=2&&q.rs.every(valid)&&new Set(q.rs.map(r=>r.camera)).size===q.rs.length);
 for(let k=1;k<fs.length;k++){
  const a=fs[k-1],b=fs[k],gap=b.t-a.t,s=a.rs[0].side;
  if(gap<.08||gap>.36||![-1,1].includes(s)||b.rs.some(r=>r.side!==s))continue;
  const pre=fs.slice(0,k).filter(q=>a.t-q.t<=.32+1e-8),post=fs.slice(k).filter(q=>q.t-b.t<=.16+1e-8);
  if(pre.length<8||post.length<4||pre.filter(q=>q.rs.length===2).length<3||
    [pre,post].some(p=>p.some((q,i)=>q.rs.some(r=>r.side!==s)||i&&q.t-p[i-1].t>.045))||
    post.at(-1).t-post[0].t<.059){reject('insufficient_arcs');continue;}
  const ps=pre.flatMap((f,i)=>f.rs.map(r=>({t:f.t,arc:0,r:ray(r),i})));
  const qs=post.flatMap((f,i)=>f.rs.map(r=>({t:f.t,arc:1,r:ray(r),i})));
  const all=ps.concat(qs),train=all.filter(q=>q.arc===0?q.i%4!==0:q.i!==1),test=all.filter(q=>!train.includes(q));
  const mid=(a.t+b.t)/2,free=solve(train,mid,null,false);
  if(!free){reject('free_unresolved');continue;}
  const fr=Math.sqrt(test.reduce((u,q)=>u+error(free,mid,q)**2,0)/test.length);
  const local=[],N=Math.ceil(gap/.005);
  for(let i=0;i<=N;i++){
   const t=a.t+gap*i/N,f=solve(train,t,{axis:1,p:10+s*R},true);
   if(!f||f.sigma>.15||f.chi>2.5||f.peak>4){reject('fit');continue;}
   const p=f.position,[u,v]=f.velocity;
   const last=post.at(-1).t,lp=pos(f,t,last,1);
   if(-s*u[1]<2||s*v[1]<0||s*v[1]>2.5||norm(u)>40||norm(v)>8||
     p[2]<.15||p[2]+2*f.sigma>.85||p[0]<R||p[0]>10-R||
     lp[2]<.02||lp[2]>.35||v[2]-9.81*(last-t)>-1.0||
     f.points.some(p=>s*(p[1]-10)<-.015||p[2]<-.04)){reject('physics');continue;}
   const rms=Math.sqrt(test.reduce((u,q)=>u+error(f,t,q)**2,0)/test.length);
   if(!Number.isFinite(fr)||rms>2.5||fr<3||fr<1.6*rms||free.cost-f.cost<15){reject('holdout');continue;}
   const kink=solve(train,t,null,true);
   if(kink&&kink.cost<f.cost-10){reject('kink');continue;}
   const ft=t+(v[2]+Math.sqrt(v[2]**2+19.62*(p[2]-R)))/9.81,fp=pos(f,t,ft,1);
   if(ft<last-.01||ft>last+.12||s*(fp[1]-10)<R||s*(fp[1]-10)>.65||f.positionSigma(ft,1)>.25){reject('floor_extrapolation');continue;}
   // Leave one POST time out at a time (not individual duplicated rays).
   // Every refit must remain close to the observed/fitted descending suffix.
   const alternatives=[];
   for(let j=0;j<post.length;j++){
    const ff=solve(all.filter(q=>q.arc===0||q.i!==j),t,{axis:1,p:10+s*R},true);
    if(!ff||ff.sigma>.2||ff.chi>3||qs.filter(q=>q.i===j).some(q=>error(ff,t,q)>4))break;
    const pp=ff.position,vv=ff.velocity[1];
    if(pp[2]<=R||s*vv[1]<0||s*vv[1]>2.5||norm(vv)>8)break;
    const tt=t+(vv[2]+Math.sqrt(vv[2]**2+19.62*(pp[2]-R)))/9.81,xx=pos(ff,t,tt,1);
    if(Math.abs(tt-ft)>.06||norm(sub(xx,fp))>.20||s*(xx[1]-10)<R||ff.positionSigma(tt,1)>.25)break;
    alternatives.push({t:tt,xyz:xx});
   }
   if(alternatives.length!==post.length){reject('loo');continue;}
   local.push({t,side:s,xyz:p,preVelocity:u,postVelocity:v,trainChi:f.chi,testRms:rms,freeRms:fr,sigma:f.sigma,lastObserved:last,lastObservedFit:lp,projectedFloor:{t:ft,xyz:fp,observed:false},loo:alternatives,conditionalWinnerSide:-s,readyAt:Math.max(...pre.concat(post).map(f=>f.readyAt??f.t)),supportFrames:pre.length+post.length,postFrames:post.length,postRayIds:post.flatMap(f=>f.rs.map(r=>r.observationId)),cost:f.cost,observedFloor:false,confirmed:false,scoreEligible:false});
  }
  if(local.length){
   local.sort((a,b)=>a.cost-b.cost);
   const best=local[0],near=local.filter(q=>q.cost<=best.cost+8);
   if(near.some(q=>Math.abs(q.t-best.t)>.04||norm(sub(q.projectedFloor.xyz,best.projectedFloor.xyz))>.20)){reject('time_ambiguity');continue;}
   candidates.push({...best,plausibleTimeFits:near.length});
  }
 }
 const hypotheses=[];
 for(const q of candidates.sort((a,b)=>a.cost-b.cost))if(!hypotheses.some(p=>Math.abs(p.t-q.t)<.18))hypotheses.push(q);
 return {counts,hypotheses,scoreEligible:false};
}
module.exports={fitMonoNetDrop};
