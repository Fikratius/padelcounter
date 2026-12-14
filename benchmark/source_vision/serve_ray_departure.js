'use strict';
// Research only. Fit the outgoing flight directly to temporally spaced rays.
// A feasible serving region and earlier rays constrain the missing contact;
// never infer legal service, attempt number, player identity or score.
const {ray,valid,inCourt}=require('../../engine/vision/ray-flight');
const {solve}=require('../../engine/vision/glass-ray-fit');
const norm=a=>Math.hypot(...a),sub=(a,b)=>a.map((v,i)=>v-b[i]),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
function fitDeparture(post,pre,players){
 if(post.length<5||pre.length<3)return {status:'support'};
 const t=post[0].t,lo=pre.at(-1).t;
 if(t-lo<.025||t-lo>.45+1e-8||post.at(-1).t-t<.079||post.at(-1).t-t>.24+1e-8||post.some((f,i)=>i&&f.t-post[i-1].t>.085))return {status:'timing'};
 if(!players||Math.abs(players.t-lo)>.12||players.players.length!==4||players.players.filter(p=>p.side===-1).length!==2)return {status:'player_context'};
 const side=post[0].rays[0]?.side;
 if(![-1,1].includes(side))return {status:'side'};
 const collect=fs=>fs.flatMap(f=>f.rays.filter(r=>valid(r)&&r.side===side&&r.provenance==='input_ray').map(r=>({t:f.t,r:ray(r),arc:0})));
 const ss=collect(post),earlier=collect(pre);
 if(ss.length<8||earlier.length<3||new Set(ss.map(s=>s.r.camera)).size<2)return {status:'ray_support'};
 const fit=solve(ss,t,null,false);
 if(!fit||fit.chi>3||fit.peak>5||fit.sigma>.35||norm(fit.velocity[0])>35||-side*fit.velocity[0][1]<6||!fit.points.every(inCourt))return {status:'flight'};
 const pos=fit.position,v=fit.velocity[0];
 const at=d=>pos.map((x,j)=>x+d*v[j]-(j===2?4.905*d*d:0));
 const candidates=[];
 for(let h=lo;h<=t+.0001;h+=.01){
  const d=h-t,p=at(d);
  if(p[0]<0||p[0]>10||p[1]<0||p[1]>20||Math.abs(p[1]-10)<6.65||p[2]<.03||p[2]>1.35||-side*(pos[1]-p[1])<1.8||fit.positionSigma(h)>.65)continue;
  const near=players.players.filter(q=>q.side===side).map(q=>({q,d:Math.hypot(q.xy[0]-p[0],q.xy[1]-p[1])})).sort((a,b)=>a.d-b.d);
  if(near.length!==2||near[0].d>1.8||near[1].d-near[0].d<.35||Math.abs(near[0].q.xy[1]-10)<6.65)continue;
  if(!players.players.some(q=>q.side===-side&&(q.xy[0]-5)*(near[0].q.xy[0]-5)<0&&Math.abs(q.xy[1]-10)>=4))continue;
  // Earlier observed rays must pass near the putative preparation position.
  // This is a conservative spatial compatibility check, not a reconstruction.
  const distances=earlier.map(s=>{const a=sub(p,s.r.origin),depth=dot(a,s.r.direction);return depth>0?norm(a.map((x,j)=>x-depth*s.r.direction[j])):Infinity;});
  if(distances.filter(x=>x<=.55).length<3)continue;
  candidates.push({t:h,xyz:p,serverXY:near[0].q.xy,sigma:fit.positionSigma(h)});
 }
 if(!candidates.length)return {status:'no_departure_region'};
 return {status:'conditional_departure',interval:[candidates[0].t,candidates.at(-1).t],postStart:t,side,velocity:v,rayCount:ss.length,preRayCount:earlier.length,positionSigma:fit.sigma,readyAt:Math.max(...pre.concat(post).map(f=>f.readyAt),players.t),confirmed:false,legal:null,attempt:null,scoreEligible:false};
}
module.exports={fitDeparture};
