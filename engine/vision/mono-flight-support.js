'use strict';
// Recover a short metric flight hypothesis directly from timed bearings.
// Gravity supplies scale only if curvature is observable. A model fit is
// not measured depth, a collision, ball identity or a verified point.
const {solve}=require('./glass-ray-fit'),{ray,valid}=require('./ray-flight');
const norm=a=>Math.hypot(...a),sub=(a,b)=>a.map((v,i)=>v-b[i]),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const xyz=(f,t,u)=>f.position.map((v,j)=>v+(u-t)*f.velocity[0][j]-(j===2?4.905*(u-t)**2:0));
const finite=Number.isFinite;
function residual(f,t,q){
 const d=sub(xyz(f,t,q.t),q.r.origin),z=dot(d,q.r.direction);
 return z>.045?norm(d.map((v,j)=>v-z*q.r.direction[j]))/Math.max(.003,z*q.r.angularSigma):Infinity;
}
function fitMonoFlight(rows){
 if(!Array.isArray(rows)||rows.length<8||rows.length>30)return {status:'support'};
 const start=rows[0].t,end=rows.at(-1).t,t=(start+end)/2;
 if(end-start<.18-1e-8||end-start>.50+1e-8)return {status:'span'};
 const s=rows[0].rs?.[0]?.side;
 if(![-1,1].includes(s)||rows.some((q,i)=>!finite(q.t)||!finite(q.readyAt)||q.readyAt<q.t||i&&(q.t<=rows[i-1].t||q.t-rows[i-1].t>.085+1e-8)||q.rs?.length!==1||!q.rs.every(r=>valid(r)&&r.side===s&&r.provenance==='input_ray'&&!r.predicted&&finite(r.readyAt)&&r.readyAt<=q.readyAt)))return {status:'clock_or_rays'};
 const samples=rows.map((q,i)=>({t:q.t,arc:0,r:ray(q.rs[0]),i})),fits=[];
 for(const phase of [0,1]){
  const train=samples.filter(q=>q.i%3!==phase),test=samples.filter(q=>q.i%3===phase);
  const f=solve(train,t,null,false);
  if(!f)return {status:'depth_or_residual',reason:'solver_failed'};
  const failures=[];if(f.sigma>.25)failures.push('fit_sigma');if(f.chi>2.5)failures.push('chi');if(f.peak>4)failures.push('peak');if(Math.max(f.positionSigma(start),f.positionSigma(end))>.35)failures.push('endpoint_sigma');
  if(failures.length)return {status:'depth_or_residual',reason:failures.join('+')};
  const er=Math.sqrt(test.reduce((sum,q)=>sum+residual(f,t,q)**2,0)/test.length);
  if(er>2.5)return {status:'holdout'};
  for(let i=0;i<=12;i++){
   const u=start+(end-start)*i/12,p=xyz(f,t,u),v=f.velocity[0].map((x,j)=>x-(j===2?9.81*(u-t):0));
   if(p[0]<0||p[0]>10||p[1]<0||p[1]>20||p[2]<.0325||p[2]>7||Math.sign(p[1]-10)!==s||norm(v)>40)return {status:'physical'};
  }
  fits.push({f,er});
 }
 const [a,b]=fits.map(q=>q.f),first=xyz(a,t,start),last=xyz(a,t,end);
 if(Math.max(norm(sub(first,xyz(b,t,start))),norm(sub(last,xyz(b,t,end))))>.15||norm(sub(a.velocity[0],b.velocity[0]))>2)return {status:'unstable'};
 const speed=norm(sub(last,first))/(end-start);
 if(speed<2||speed>40)return {status:'motion'};
 return {status:'flight_hypothesis',t:end,start,readyAt:Math.max(...rows.map(q=>q.readyAt)),side:s,
  first,last,sigma:Math.max(a.positionSigma(start),a.positionSigma(end),b.positionSigma(start),b.positionSigma(end)),
  velocity:a.velocity[0].map((v,j)=>v-(j===2?9.81*(end-t):0)),holdoutRms:fits.map(q=>q.er),
  observationIds:samples.map(q=>q.r.observationId),modelAssisted:true,observed:false,confirmed:false,scoreEligible:false};
}
function createMonoFlightSupport(){
 let rows=[],last=-Infinity,lastScan=-Infinity;
 const counts={scans:0},events=[],rejections={};
 function push(f){
  if(!finite(f.t)||f.t<=last||!finite(f.readyAt)||f.readyAt<f.t)throw Error('invalid mono support clock');
  last=f.t;
  const rs=(f.candidates??[]).filter(r=>valid(r)&&r.provenance==='input_ray'&&!r.predicted&&finite(r.readyAt)&&r.readyAt>=f.t&&r.readyAt<=f.readyAt);
  if(rs.length!==1){if(rows.length&&f.t-rows.at(-1).t>.085)rows=[];return null;}
  if(rows.length&&(f.t-rows.at(-1).t>.085+1e-8||rs[0].side!==rows.at(-1).rs[0].side))rows=[];
  rows.push({t:f.t,readyAt:f.readyAt,rs});rows=rows.filter(q=>f.t-q.t<=.50+1e-8);
  if(rows.length<8||f.t-rows[0].t<.18-1e-8||f.t-lastScan<.10-1e-8)return null;
  lastScan=f.t;counts.scans++;
  const q=fitMonoFlight(rows);counts[q.status]=(counts[q.status]??0)+1;
  if(q.status!=='flight_hypothesis'){const k=q.reason??q.status;rejections[k]=(rejections[k]??0)+1;return null;}
  events.push(q);return q;
 }
 return {push,report:()=>({counts:{...counts},rejections:{...rejections},events:events.slice(),scoreEligible:false})};
}
module.exports={fitMonoFlight,createMonoFlightSupport};
