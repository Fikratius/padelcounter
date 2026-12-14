'use strict';
// A single camera + an assumed glass plane can fix scale CONDITIONALLY.
// The same image track can also be produced by an interior impulse. Keep
// that ambiguity explicit and never promote these fits to scoring evidence.
const {ray,valid,inCourt}=require('./ray-flight');
const {solve,physical,walls}=require('./glass-ray-fit');
const norm=a=>Math.hypot(...a),sub=(a,b)=>a.map((x,i)=>x-b[i]);
function collect(pre,post){
 const samples=[];let camera=null,origin=null,side=null,last=-Infinity;
 for(const [arc,fs] of [pre,post].entries()){
  if(fs.length<5||fs.at(-1).t-fs[0].t<.06-1e-8||fs.at(-1).t-fs[0].t>.25+1e-8)return null;
  for(let i=0;i<fs.length;i++){
   const f=fs[i],raw=f.rayEvidence??[];
   if(!Number.isFinite(f.t)||f.t<=last||(i&&f.t-last>.05+1e-8)||raw.length!==1||!valid(raw[0]))return null;
   const q=raw[0];if(q.side===0||q.predicted||q.provenance==='prediction')return null;
   const r=ray(q);
   if(camera!==null&&(camera!==r.camera||side!==r.side||norm(sub(origin,r.origin))>1e-6))return null;
   camera=r.camera;side=r.side;origin=r.origin;last=f.t;samples.push({t:f.t,arc,r});
  }
 }
 return {samples,camera,origin,side};
}
function plausible(f,side){
 return f&&f.chi<=3&&f.peak<=5&&f.velocity.every(v=>norm(v)<=45)&&f.points.every(p=>inCourt(p)&&p[0]>=-.04&&p[0]<=10.04&&p[1]>=-.04&&p[1]<=20.04&&p[2]>=0&&Math.sign(p[1]-10)===side);
}
function fitMonoGlass(pre,post,{minGap=.008,maxGap=.24,step=.005,maxSigma=.30,anchorFrames=[]}={}){
 const lo=pre.at(-1)?.t,hi=post[0]?.t;
 if(![minGap,maxGap,step,maxSigma].every(Number.isFinite)||minGap<.001||maxGap>.24||step<.002||maxSigma<=0)throw Error('invalid mono fit limits');
 if(!(hi-lo>=minGap-1e-8&&hi-lo<=maxGap+1e-8))return {status:'gap'};
 const c=collect(pre,post);if(!c)return {status:'support'};
 const {samples,side,origin}=c,candidates=[],n=Math.ceil((hi-lo)/step);
 // Optional earlier measured stereo rays on the SAME uninterrupted pre-arc.
 // They are separate from mono samples and retain their actual camera origins.
 const anchors=[];
 if(anchorFrames.length){
  if(!Array.isArray(anchorFrames)||anchorFrames.length<2||anchorFrames.length>20||pre[0].t-anchorFrames.at(-1).t>.05+1e-8||!(anchorFrames.at(-1).t<pre[0].t)||pre.at(-1).t-anchorFrames[0].t>.35+1e-8)return {status:'anchor_support'};
  let previous=-Infinity,peer=null,peerOrigin=null;
  for(const f of anchorFrames){
   const rr=f.rayEvidence??[];
   if(!Number.isFinite(f.t)||f.t<=previous||(previous!==-Infinity&&f.t-previous>.05+1e-8)||rr.length!==2||rr.some(q=>!valid(q)||q.side!==side||q.predicted||q.provenance==='prediction'||q.provenance==='temporal_pixel_supported')||new Set(rr.map(q=>q.camera)).size!==2)return {status:'anchor_support'};
   const rs=rr.map(ray),a=rs.find(q=>q.camera===c.camera),b=rs.find(q=>q.camera!==c.camera);
   if(!a||!b||norm(sub(a.origin,origin))>1e-6||norm(sub(a.origin,b.origin))<.05||(peer!==null&&(peer!==b.camera||norm(sub(peerOrigin,b.origin))>1e-6)))return {status:'anchor_support'};
   peer=b.camera;peerOrigin=b.origin;previous=f.t;anchors.push(...rs.map(r=>({t:f.t,arc:0,r})));
  }
  samples.unshift(...anchors);
 }
 for(let i=0;i<=n;i++){
  const t=lo+(hi-lo)*i/n;
  for(const w of walls){
   if(w.id==='back0'&&side===1||w.id==='back20'&&side===-1)continue;
   const f=solve(samples,t,w);
   if(plausible(f,side)&&physical(f,w)&&f.sigma<=maxSigma)candidates.push({...f,t,wall:w});
  }
 }
 if(!candidates.length)return {status:'geometry'};
 candidates.sort((a,b)=>a.cost-b.cost);
 const a=candidates[0],near=candidates.filter(b=>b.cost<=a.cost+6);
 if(near.some(b=>b.wall.id!==a.wall.id||norm(sub(a.position,b.position))>.35))return {status:'surface_ambiguous',surfaces:[...new Set(near.map(b=>b.wall.id))]};
 const timeInterval=[Math.min(...near.map(b=>b.t)),Math.max(...near.map(b=>b.t))];
 if(timeInterval[1]-timeInterval[0]>.10)return {status:'time_ambiguous'};
 // Profile plausible depths along the contact line, using parallel planes.
 // This supplies explicit counterexamples to a wall interpretation, not a
 // calibrated exhaustive likelihood test. Never use lack of counterexample
 // to certify material or identity. Free-flight profile uses same rays.
 let interior=null,free=null;
 for(const t of [...new Set([a.t,timeInterval[0],timeInterval[1]])]){
  for(const scale of [.25,.4,.55,.7,.8,.9,.95,1]){
   const p=origin[a.wall.axis]+scale*(a.wall.p-origin[a.wall.axis]);
   const plane={axis:a.wall.axis,p};
   if(scale<1&&Math.abs(p-a.wall.p)>.30){
    const f=solve(samples,t,plane);
    if(plausible(f,side)&&(!interior||f.cost<interior.cost))interior={cost:f.cost,xyz:f.position,t};
   }
   const f=solve(samples,t,plane,false);
   if(plausible(f,side)&&(!free||f.cost<free.cost))free={cost:f.cost,xyz:f.position,t};
  }
 }
 if(free&&free.cost-a.cost<12)return {status:'free_flight_competes',delta:free.cost-a.cost};
 const interiorCompetes=!!interior&&interior.cost<=a.cost+12;
 return {status:'conditional_glass',kind:'glass',surface:a.wall.id,camera:c.camera,t:a.t,xyz:a.position,sigma:a.sigma,preVelocity:a.velocity[0],postVelocity:a.velocity[1],velocitySigma:a.velocitySigma,timeInterval,cost:a.cost,interiorAlternative:interior,interiorCompetes,freeAlternative:free,rayCount:samples.length,anchorRayCount:anchors.length,depthCondition:anchors.length?'earlier_stereo_rays_and_assumed_glass_plane':'assumed_glass_plane',depthIdentified:false,observed:false,confirmed:false,identityCertified:false,scoreEligible:false,immSeedEligible:false};
}
function scanMonoGlass(frames,{minGap=.025,maxGap=.24,arcSpan=.18,useEarlierStereo=true,...opts}={}){
 if(!Array.isArray(frames)||frames.some((f,i)=>!Number.isFinite(f.t)||(i&&f.t<=frames[i-1].t))||!(arcSpan>=.06&&arcSpan<=.25))throw Error('invalid mono timeline');
 const fs=frames.filter(f=>f.rayEvidence?.length),events=[],status={};
 // Scan gaps and (optionally) continuously visible impacts. Do not mix
 // camera identities or discard competing rays inside the tested arcs.
 for(let k=1;k<fs.length;k++){
  const lo=fs[k-1].t,hi=fs[k].t,gap=hi-lo;if(gap<minGap-1e-8||gap>maxGap+1e-8)continue;
  if(fs[k-1].rayEvidence.length!==1||fs[k].rayEvidence.length!==1||fs[k-1].rayEvidence[0].camera!==fs[k].rayEvidence[0].camera)continue;
  let left=k-1,right=k;while(left>0&&lo-fs[left-1].t<=arcSpan+1e-8&&fs[left-1].rayEvidence.length===1&&fs[left-1].rayEvidence[0].camera===fs[k].rayEvidence[0].camera)left--;
  while(right+1<fs.length&&fs[right+1].t-hi<=arcSpan+1e-8&&fs[right+1].rayEvidence.length===1&&fs[right+1].rayEvidence[0].camera===fs[k].rayEvidence[0].camera)right++;
  const pre=fs.slice(left,k),post=fs.slice(k,right+1),anchorFrames=[];
  if(useEarlierStereo)for(let j=left-1;j>=0&&pre[0].t-fs[j].t<=.10+1e-8&&anchorFrames.length<20;j--){
   const f=fs[j],next=anchorFrames[0]??pre[0],rs=f.rayEvidence;
   if(next.t-f.t>.05+1e-8||rs.length!==2||!rs.some(r=>r.camera===pre[0].rayEvidence[0].camera)||rs.some(r=>r.provenance==='temporal_pixel_supported'||r.predicted||r.provenance==='prediction'))break;
   anchorFrames.unshift(f);
  }
  const anchors=anchorFrames.length>=2?anchorFrames:[];
  const q=fitMonoGlass(pre,post,{...opts,minGap,maxGap,anchorFrames:anchors});
  status[q.status]=(status[q.status]??0)+1;
  if(q.status==='conditional_glass')events.push({...q,readyAt:Math.max(...[...anchors,...pre,...post].map(f=>Math.max(f.t,f.readyAt??f.t)))});
 }
 return {events,status,confirmed:false,scoreEligible:false};
}
module.exports={fitMonoGlass,scanMonoGlass};
