'use strict';
// Pair association only: a geometrically plausible pair is not an observed
// 3D point. Keep individual pixel support, never manufacture a second ray.
const {positionAt,pathDistance}=require('./temporal-pixel');
const {triangulate}=require('./tracker');
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),sub=(a,b)=>a.map((x,i)=>x-b[i]),norm=a=>Math.hypot(...a);
const unit=a=>a.map(x=>x/norm(a));
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const median=a=>{const b=a.slice().sort((x,y)=>x-y);return b[Math.floor(b.length/2)];};
function evaluate(a,b,p,q){
 const fa=a.batch.frames,fb=b.batch.frames;
 const by=new Map(fb.map((f,i)=>[f.t,i])),errors=[],depths=[],times=[];let support=0,feasible=0;
 for(let i=0;i<fa.length;i++){
  const j=by.get(fa[i].t);if(j===undefined||p.responses[i]<2||q.responses[j]<2)continue;
  support++;
  const ray=(v,f,k,c)=>{const xy=positionAt(v.p,f,k,c.batch.frames[0].t);return {...c.cam.ray(xy[0]+c.batch.roi[0],xy[1]+c.batch.roi[1]),angularSigma:.004};};
  const u=ray(p,fa[i],i,a),v=ray(q,fb[j],j,b),baseline=sub(v.origin,u.origin),du=unit(u.direction),dv=unit(v.direction);
  const n=cross(baseline,du),m=cross(baseline,dv);
  if(norm(n)<1e-8||norm(m)<1e-8)continue;
  // Symmetric epipolar residual in approximate pixel units.
  const e=.5*(Math.abs(dot(unit(n),dv))*Math.min(b.cam.fx,b.cam.fy)+Math.abs(dot(unit(m),du))*Math.min(a.cam.fx,a.cam.fy));
  errors.push(e);
  // Relax sigma only for association feasibility; do not export this point.
  const xyz=triangulate([u,v],{minAngle:.003,maxGap:.12,maxSigma:20});
  if(xyz&&Math.sign(xyz.position[0])===a.cam.side&&e<=2.5){feasible++;depths.push(xyz.position);times.push(fa[i].t);}
 }
 if(support<3||errors.length<3||feasible<3||feasible/support<.6||median(errors)>1.5)return null;
 // Reject a pair that implies repeated impossible jumps even after allowing
 // substantial depth noise on the 12 cm baseline. This is a soft penalty.
 let jumps=0;
 for(let i=1;i<depths.length;i++)if(norm(sub(depths[i],depths[i-1]))>45*(times[i]-times[i-1])+1.5)jumps++;
 if(jumps>Math.max(1,Math.floor((depths.length-1)/2)))return null;
 const geometry=median(errors),score=p.score+q.score-1.6*geometry-.75*jumps-.6*(support-feasible);
 return {p,q,score,geometry,support,feasible,jumps};
}
function associate(a,b,{margin=.7}={}){
 if(a.cam.side!==b.cam.side||a.cam.id===b.cam.id)return {status:'not_pair'};
 const pairs=[];
 for(const p of a.alts)for(const q of b.alts){const r=evaluate(a,b,p,q);if(r)pairs.push(r);}
 pairs.sort((x,y)=>y.score-x.score);
 const best=pairs[0];if(!best)return {status:'incompatible',pairs:0};
 const rival=pairs.find(r=>pathDistance(r.p.p,best.p.p,a.batch.frames)>2||pathDistance(r.q.p,best.q.p,b.batch.frames)>2);
 if(rival&&best.score-rival.score<margin)return {status:'ambiguous',pairs:pairs.length};
 return {status:'paired',pairs:pairs.length,hits:[best.p,best.q],geometry:best.geometry,support:best.support,confirmed:false};
}
module.exports={associate,evaluate};