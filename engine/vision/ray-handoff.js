'use strict';
// Conditional same-ball handoff using bearings on both sides.
// A successful fit is not a contact or independent identity certificate.
const {ray,valid}=require('./ray-flight'),{solve}=require('./glass-ray-fit');
const norm=a=>Math.hypot(...a),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),sub=(a,b)=>a.map((x,i)=>x-b[i]);
function residual(f,t,s){
 const dt=s.t-t,p=f.position.map((x,i)=>x+dt*f.velocity[0][i]-(i===2?4.905*dt*dt:0)),d=sub(p,s.r.origin),z=dot(d,s.r.direction);
 return z<=.045?Infinity:norm(d.map((x,i)=>x-z*s.r.direction[i]))/Math.max(.003,z*s.r.angularSigma);
}
function fitHandoff(pre,post,{maxGap=.8,accelerationAllowance=4,minFrames=5,maxArcGap=.061,minRays=10}={}){
 const fail=status=>({status,confirmed:false,scoreEligible:false});
 if(pre.length<minFrames||post.length<minFrames)return fail('insufficient_support');
 const all=pre.concat(post),lo=pre.at(-1).t,hi=post[0].t,gap=hi-lo,t=(lo+hi)/2;
 if(gap<=0||gap>maxGap||all.some((f,i)=>!Number.isFinite(f.t)||i&&f.t<=all[i-1].t||!Array.isArray(f.rs)||!f.rs.length||f.rs.some(r=>!valid(r))))return fail('invalid_window');
 const side=pre[0].rs[0].side;
 if(![-1,1].includes(side)||pre.some(f=>f.rs.some(r=>r.side!==side))||post.some(f=>f.rs.some(r=>r.side!==-side)))return fail('not_opposite_pairs');
 if([pre,post].some(a=>a.at(-1).t-a[0].t<.06||a.some((f,i)=>i&&f.t-a[i-1].t>maxArcGap)))return fail('fragmented_support');
 const ss=[pre,post].flatMap((a,k)=>a.flatMap((f,i)=>f.rs.map(r=>({t:f.t,arc:0,r:ray(r),test:i%4===0}))));
 if(ss.length<minRays||new Set(ss.map(s=>s.r.camera)).size<2)return fail('insufficient_ray_support');
 const tr=ss.filter(s=>!s.test),te=ss.filter(s=>s.test),f=solve(tr,t,null,false);
 if(!f||f.chi>2.5||f.peak>5||f.sigma>.4)return fail('inconsistent_flight');
 const rms=Math.sqrt(te.reduce((s,q)=>s+residual(f,t,q)**2,0)/te.length);
 if(!Number.isFinite(rms)||rms>3)return fail('heldout_rejected');
 const v=f.velocity[0],tc=(10-f.position[1])/v[1];
 if(-side*v[1]<2||norm(v)>45||f.points.some(p=>p[0]<-.05||p[0]>10.05||p[1]<-.05||p[1]>20.05||p[2]<-.04||p[2]>8)||t+tc<lo||t+tc>hi)return fail('direction_or_crossing');
 const p=f.position.map((x,i)=>x+tc*v[i]-(i===2?4.905*tc*tc:0));
 const err=3*f.positionSigma(t+tc)+.025+accelerationAllowance*gap*gap/8,terr=err/Math.abs(v[1]),zerr=err+Math.abs(v[2]-9.81*tc)*terr+4.905*terr*terr;
 if(t+tc-terr<lo||t+tc+terr>hi||p[0]-err<.0325||p[0]+err>9.9675)return fail('uncertain_crossing_geometry');
 const height=[p[2]-zerr-.0325,p[2]+zerr+.0325];
 // Conservative upper tape at 0.92m; do not infer a net collision from
 // a below-tape free-flight extrapolation.
 return {status:height[0]>.92?'conditional_clear_crossing':'uncertain_tape_clearance',t:t+tc,readyAt:post.at(-1).t,xyz:p,side:-side,heightEnvelope:height,gapSeconds:gap,testRms:rms,confirmed:false,identityCertified:false,scoreEligible:false};
}
function scanHandoffs(frames,{sparse=false}={}){
 const fs=frames.filter(f=>f.rs.length),events=[],counts={};
 for(let i=1;i<fs.length;i++){
  const a=fs[i-1],b=fs[i];if(a.rs[0].side===b.rs[0].side)continue;
  let l=i-1,j=i;while(l>0&&a.t-fs[l-1].t<=.20+1e-8)l--;while(j+1<fs.length&&fs[j+1].t-b.t<=.20+1e-8)j++;
  const pre=fs.slice(l,i),post=fs.slice(i,j+1);
  let r=fitHandoff(pre,post);
  if(sparse&&r.status!=='conditional_clear_crossing'){
   // Nested measured arc lengths; no synthetic measurements are inserted.
   const candidates=[];
   for(const width of [.12,.20,.32]){
    const a=fs.slice(Math.max(0,i-18),i).filter(f=>fs[i-1].t-f.t<=width+1e-8),b=fs.slice(i,i+18).filter(f=>f.t-fs[i].t<=width+1e-8);
    const q=fitHandoff(a,b,{minFrames:3,maxArcGap:.12,minRays:10});
    if(q.xyz)candidates.push(q);
   }
   const clear=candidates.filter(q=>q.status==='conditional_clear_crossing');
   if(clear.length>=2&&candidates.every(q=>q.status==='conditional_clear_crossing'&&norm(sub(q.xyz,clear[0].xyz))<=.25&&Math.abs(q.t-clear[0].t)<=.04))r={...clear[0],method:'sparse_multiscale_agreement'};
   else if(candidates.length)r={status:'sparse_ambiguous',confirmed:false,scoreEligible:false};
  }
  counts[r.status]=(counts[r.status]??0)+1;
  if(r.xyz)events.push(r);
 }
 return {counts,events,scoreEligible:false};
}
module.exports={fitHandoff,scanHandoffs};
