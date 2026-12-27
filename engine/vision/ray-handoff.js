'use strict';
// Conditional same-ball handoff using bearings on both sides.
// A successful fit is not a contact or independent identity certificate.
const {ray,valid}=require('./ray-flight'),{solve}=require('./glass-ray-fit');
const norm=a=>Math.hypot(...a),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),sub=(a,b)=>a.map((x,i)=>x-b[i]);
function residual(f,t,s){
 const dt=s.t-t,p=f.position.map((x,i)=>x+dt*f.velocity[0][i]-(i===2?4.905*dt*dt:0)),d=sub(p,s.r.origin),z=dot(d,s.r.direction);
 return z<=.045?Infinity:norm(d.map((x,i)=>x-z*s.r.direction[i]))/Math.max(.003,z*s.r.angularSigma);
}
// Shared bearing fit for delayed continuity and the offline handoff scan.
function fitArc(pre,post,{maxGap=.8,minFrames=5,maxArcGap=.061,minRays=10,sameSide=false}={}){
 const fail=status=>({status,confirmed:false,scoreEligible:false});
 if(pre.length<minFrames||post.length<minFrames)return fail('insufficient_support');
 const all=pre.concat(post),lo=pre.at(-1).t,hi=post[0].t,gap=hi-lo,t=(lo+hi)/2;
 if(gap<=0||gap>maxGap+1e-8||all.some((f,i)=>!Number.isFinite(f.t)||i&&f.t<=all[i-1].t||!Array.isArray(f.rs)||!f.rs.length||f.rs.some(r=>!valid(r))))return fail('invalid_window');
 const side=pre[0].rs[0].side;
 if(![-1,1].includes(side)||pre.some(f=>f.rs.some(r=>r.side!==side))||post.some(f=>f.rs.some(r=>r.side!==(sameSide?side:-side))))return fail('not_opposite_pairs');
 if([pre,post].some(a=>a.at(-1).t-a[0].t<.06||a.some((f,i)=>i&&f.t-a[i-1].t>maxArcGap)))return fail('fragmented_support');
 const ss=[pre,post].flatMap((a,k)=>a.flatMap((f,i)=>f.rs.map(r=>({t:f.t,arc:0,r:ray(r),test:i%4===0}))));
 if(ss.length<minRays||new Set(ss.map(s=>s.r.camera)).size<2)return fail('insufficient_ray_support');
 const tr=ss.filter(s=>!s.test),te=ss.filter(s=>s.test),f=solve(tr,t,null,false);
 if(!f||f.chi>2.5||f.peak>5||f.sigma>.4)return fail('inconsistent_flight');
 const rms=Math.sqrt(te.reduce((s,q)=>s+residual(f,t,q)**2,0)/te.length);
 if(!Number.isFinite(rms)||rms>3)return fail('heldout_rejected');
 return {f,t,gap,lo,hi,side,rms};
}
function fitHandoff(pre,post,options={}){
 const arc=fitArc(pre,post,{...options,sameSide:false});
 if(!arc.f)return arc;
 const result=crossing(arc,options.accelerationAllowance??4);
 if(result.xyz)result.readyAt=Math.max(...pre.concat(post).map(p=>p.readyAt??p.t));
 return result;
}
function crossing({f,t,gap,lo,hi,side,rms},accelerationAllowance){
 const fail=status=>({status,confirmed:false,scoreEligible:false});
 const v=f.velocity[0],tc=(10-f.position[1])/v[1];
 if(-side*v[1]<2||norm(v)>45||f.points.some(p=>p[0]<-.05||p[0]>10.05||p[1]<-.05||p[1]>20.05||p[2]<-.04||p[2]>8)||t+tc<lo||t+tc>hi)return fail('direction_or_crossing');
 const p=f.position.map((x,i)=>x+tc*v[i]-(i===2?4.905*tc*tc:0));
 const err=3*f.positionSigma(t+tc)+.025+accelerationAllowance*gap*gap/8,terr=err/Math.abs(v[1]),zerr=err+Math.abs(v[2]-9.81*tc)*terr+4.905*terr*terr;
 if(t+tc-terr<lo||t+tc+terr>hi||p[0]-err<.0325||p[0]+err>9.9675)return fail('uncertain_crossing_geometry');
 const height=[p[2]-zerr-.0325,p[2]+zerr+.0325];
 // Conservative upper tape at 0.92m; do not infer a net collision from
 // a below-tape free-flight extrapolation.
 return {status:height[0]>.92?'conditional_clear_crossing':'uncertain_tape_clearance',t:t+tc,readyAt:hi,xyz:p,side:-side,heightEnvelope:height,gapSeconds:gap,testRms:rms,confirmed:false,identityCertified:false,scoreEligible:false};
}
// Only complete, measured flanks enter the existing solver. Predict the
// hidden ticks at release time, without revising any previous live output.
function recoverArc(pre,post,ticks,readyAt){
 const reject=status=>({status,confirmed:false,scoreEligible:false});
 if(!pre?.length||!post?.length||!ticks?.length||!Number.isFinite(readyAt)||
    pre.concat(post).some(p=>!p.rs?.length||p.t>readyAt||p.rs.some(r=>!r?.observationId||
      !Number.isFinite(r.readyAt)||r.readyAt>readyAt||r.predicted||r.interpolated||r.observed===false||
      r.provenance!=='input_ray')))return reject('invalid_support');
 const from=pre.at(-1).t,to=post[0].t;
 if(ticks.some((u,i)=>!(u>(i?ticks[i-1]:from)&&u<to)))return reject('invalid_ticks');
 const sameSide=pre[0].rs[0].side===post[0].rs[0].side;
 const ids=pre.concat(post).flatMap(p=>p.rs.map(r=>r.observationId));
 if(new Set(ids).size!==ids.length)return reject('duplicate_evidence');
 if(sameSide&&[pre,post].some(a=>a.filter(p=>p.rs.length===2).length<2))
  return reject('weak_depth');
 const arc=fitArc(pre,post,{sameSide,maxGap:sameSide ? .5 : .8});
 if(!arc.f)return arc;
 const {f,t,side,gap,rms}=arc,v=f.velocity[0];
 const event=sameSide?{status:'conditional_same_side_flight',t,side}:crossing(arc,4);
 if(!sameSide&&event.status!=='conditional_clear_crossing')return reject(event.status);
 const speed=u=>norm(v.map((x,j)=>x-(j===2?9.81*(u-t):0)));
 if(![from,to].every(u=>speed(u)>=2&&speed(u)<=45))return reject('speed_limit');
 const positions=[];
 for(const u of [from,...ticks,to]){
  const d=u-t,xyz=f.position.map((x,j)=>x+v[j]*d-(j===2?4.905*d*d:0));
  const sigma=f.positionSigma(u),margin=3*sigma+.025+gap*gap/2;
  const [x,y,z]=xyz;
  if(!Number.isFinite(margin)||sigma>.15||Math.min(x,10-x,y,20-y,z,7-z)<=margin+.0325||
     sameSide&&(y-10)*side<=margin+.0325)return reject('uncertain_surface');
  if(u>from&&u<to)positions.push({t:u,readyAt,xyz,sigma,observed:false,confirmed:false,scoreEligible:false});
 }
 return {...event,from,to,readyAt,observationIds:ids,gapSeconds:gap,testRms:rms,
  source:'delayed_ray_fit',positions,observed:false,newMeasurement:false,
  confirmed:false,identityCertified:false,scoreEligible:false};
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
module.exports={fitHandoff,scanHandoffs,recoverArc};
