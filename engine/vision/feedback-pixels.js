'use strict';
// Delayed causal feedback: each disjoint pixel batch uses only rays from
// earlier batches. Forecasts guide search but never become measurements.
const {detect,response,kernel,positionAt,alternatives}=require('./temporal-pixel');
const {createIMMFlightTracker}=require('./imm-flight');
const {valid}=require('./ray-flight');
const {associate}=require('./pixel-pair-association');
const {plan:activePlan,fixedCamera}=require('./active-search');
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=a=>Math.hypot(...a),sub=(a,b)=>a.map((x,i)=>x-b[i]);
const vec=v=>Array.isArray(v)?v:[v.x,v.y,v.z];
function cameraModel(c,p){
 const fx=p.width/(2*Math.tan(p.hfov*Math.PI/360)),fy=p.height/(2*Math.tan(p.vfov*Math.PI/360)),origin=vec(c.position),forward=vec(c.forward),right=vec(c.right);
 if(![fx,fy,...origin,...forward,...right].every(Number.isFinite)||fx<=0||fy<=0)throw Error('invalid camera');
 const projectDirection=d=>{const z=dot(d,forward);return z>.045?[p.width/2+fx*dot(d,right)/z,p.height/2-fy*d[2]/z]:null;};
 return {id:c.id,side:c.s,fx,fy,origin,forward,right,projectDirection,projectXYZ:x=>projectDirection(sub([x[1]-10,x[0]-5,x[2]],origin)),ray:(u,v)=>{const h=(u-p.width/2)/fx,z=(p.height/2-v)/fy;return {camera:c.id,side:c.s,origin:origin.slice(),direction:[forward[0]+h*right[0],forward[1]+h*right[1],forward[2]+h*right[2]+z]};}};
}
function imagePrior(history,t0,t1){
 const last=history.at(-1);if(!last||t0-last.t>.10||t0<=last.t)return null;
 const h=history.filter(p=>last.t-p.t<=.12).slice(-6);
 if(h.length<3||h.at(-1).t-h[0].t<.025)return null;
 const ts=h.map(p=>p.t-last.t),m=ts.reduce((a,b)=>a+b)/h.length,D=ts.reduce((a,b)=>a+(b-m)**2,0);
 const avg=[0,1].map(j=>h.reduce((a,b)=>a+b.xy[j],0)/h.length);
 const v=avg.map((a,j)=>h.reduce((s,b,i)=>s+(ts[i]-m)*(b.xy[j]-a),0)/D),p=avg.map((a,j)=>a-m*v[j]);
 const err=Math.sqrt(h.reduce((a,b,i)=>a+norm(sub(b.xy,p.map((x,j)=>x+v[j]*ts[i])))**2,0)/h.length);
 if(err>3||norm(v)>2400)return null;
 const dt=t0-last.t,span=t1-t0;
 return {start:p.map((x,j)=>x+v[j]*dt),end:p.map((x,j)=>x+v[j]*(dt+span)),radius:Math.max(3,Math.min(12,2+2*err+dt*35)),velocityRadius:Math.min(100,20+err*30),source:'2d_history'};
}
function projectedSigma(cam,xyz,cov){
 const p=cam.projectXYZ(xyz);if(!p)return Infinity;
 const J=[[],[]],eps=.001;
 for(let j=0;j<3;j++){
  const q=cam.projectXYZ(xyz.map((x,i)=>x+(i===j?eps:0)));if(!q)return Infinity;
  for(let k=0;k<2;k++)J[k][j]=(q[k]-p[k])/eps;
 }
 const M=J.map(a=>J.map(b=>a.reduce((s,x,i)=>s+x*dot(cov[i],b),0)));
 const trace=M[0][0]+M[1][1],disc=Math.hypot(M[0][0]-M[1][1],2*M[0][1]);
 return Math.sqrt(Math.max(0,(trace+disc)/2));
}
function priors(cam,forecast,history,t0,t1){
 const out=[],im=imagePrior(history,t0,t1);if(im)out.push(im);
 for(const h of forecast){
  const a=cam.projectXYZ(h.start),b=cam.projectXYZ(h.end);
  const s0=projectedSigma(cam,h.start,h.startCov),s1=projectedSigma(cam,h.end,h.endCov),radius=2+2*s0;
  if(a&&b&&radius<=16&&s1<=14)out.push({start:a,end:b,radius:Math.max(3,radius),velocityRadius:Math.min(100,Math.max(20,2*(s0+s1)/(t1-t0))),source:'imm',mode:h.mode});
 }
 return out;
}
function proposalBank(prior,frames,roi){
 const span=frames.at(-1).t-frames[0].t;if(!(span>0))return [];
 const bank=[],seen=new Set();
 for(const h of prior){
  const v=h.end.map((x,j)=>(x-h.start[j])/span),r=h.radius,w=h.velocityRadius;
  for(const dx of [-r,-r/2,0,r/2,r])for(const dy of [-r,-r/2,0,r/2,r])for(const dvx of [-w,0,w])for(const dvy of [-w,0,w]){
   const p={x:h.start[0]+dx-roi[0],y:h.start[1]+dy-roi[1],vx:v[0]+dvx,vy:v[1]+dvy};
   if(frames.some(f=>{const d=f.t-frames[0].t,x=p.x+p.vx*d,y=p.y+p.vy*d;return x<4||y<4||x>=f.width-4||y>=f.height-4;}))continue;
   const k=[p.x,p.y,p.vx,p.vy].map(x=>Math.round(x*2)).join('/');if(seen.has(k))continue;seen.add(k);bank.push(p);
  }
 }
 return bank;
}
// Physical path bank: offsets vary across the window but never invent
// a discontinuous position. A collision remains only a search hypothesis.
function impactBank(cam,paths,frames,roi){
 const out=[],seen=new Set(),span=frames.at(-1).t-frames[0].t;
 for(const h of paths){
  const pp=h.points.map(x=>cam.projectXYZ(x));if(pp.some(x=>!x))continue;
  const s0=projectedSigma(cam,h.points[0],h.startCov),s1=projectedSigma(cam,h.points.at(-1),h.endCov);
  if(!Number.isFinite(s0+s1)||s0>8||s1>24)continue;
  const r=Math.max(1,Math.min(5,2*s0)),v=Math.max(1,Math.min(6,s1));
  for(const dx of [-r,0,r])for(const dy of [-r,0,r])for(const ex of [-v,0,v])for(const ey of [-v,0,v]){
   const points=pp.map((p,i)=>{const a=(frames[i].t-frames[0].t)/span;return [p[0]+dx+a*ex-roi[0],p[1]+dy+a*ey-roi[1]];});
   if(points.some(([x,y],i)=>x<4||y<4||x>=frames[i].width-4||y>=frames[i].height-4))continue;
   const key=points.flat().map(x=>Math.round(x*2)).join('/');if(seen.has(key))continue;seen.add(key);
   out.push({points,mode:h.mode,eventTime:h.event.t,source:'imm_impact_path'});
  }
 }
 return out;
}
function runFeedbackPixels({frames,cameras,calibration,pixelBatches=[],immOptions={},immFeedback=true,impactFeedback=false,jointFeedback=false,activeSearch=false,retrospective=false}){
 if(!Array.isArray(frames)||frames.some((f,i)=>!Number.isFinite(f.t)||(i&&f.t<=frames[i-1].t)||(f.rayEvidence??[]).some(r=>!valid(r))))throw Error('invalid timeline');
 if(!calibration||!Number.isInteger(calibration.width)||!Number.isInteger(calibration.height)||calibration.width<=0||calibration.height<=0||!(calibration.hfov>0&&calibration.hfov<180&&calibration.vfov>0&&calibration.vfov<180))throw Error('invalid calibration');
 const models=new Map(cameras.map(c=>[c.id,cameraModel(c,calibration)])),index=new Map(frames.map((f,i)=>[f.t,i]));
 if(models.size!==cameras.length)throw Error('duplicate camera');
 const awareTracking=activeSearch||immOptions.observability===true;
 if(awareTracking&&(models.size!==4||[...models.values()].some(c=>!fixedCamera(c,calibration))||new Set([...models.values()].map(c=>fixedCamera(c,calibration).id)).size!==4))throw Error('observability requires original four distinct central cameras');
 const rows=frames.map(f=>({t:f.t,readyAt:f.t,rayEvidence:(f.rayEvidence??[]).map(r=>({...r,provenance:'input_ray',readyAt:f.t}))}));
 const batches=new Map();
 for(const b of pixelBatches){
  if(!models.has(b.camera)||!Array.isArray(b.frames)||b.frames.length<3||b.frames.length>15||!Array.isArray(b.roi)||b.roi.length!==2||!b.roi.every(Number.isInteger)||!(Number.isFinite(b.noise)&&b.noise>0))throw Error('invalid batch');
  if(b.frames.some((f,i)=>!index.has(f.t)||(i&&f.t<=b.frames[i-1].t)||!Number.isInteger(f.width)||!Number.isInteger(f.height)||f.pixels.length!==f.width*f.height||b.roi[0]<0||b.roi[1]<0||b.roi[0]+f.width>calibration.width||b.roi[1]+f.height>calibration.height))throw Error('invalid pixel geometry');
  const start=b.frames[0].t,end=b.frames.at(-1).t,key=start+'/'+end,list=batches.get(key)??[];
  if(list.some(x=>x.camera===b.camera))throw Error('duplicate camera batch');list.push(b);batches.set(key,list);
 }
 const blocks=[...batches.values()].sort((a,b)=>a[0].frames[0].t-b[0].frames[0].t);
 const tr=createIMMFlightTracker({...immOptions,temporal:true,...(activeSearch?{observability:true,depthMixture:true}:{})}),history=new Map(),strongAt=new Map(),diag={batches:pixelBatches.length,immPrior:0,imagePrior:0,noPrior:0,accepted:0,rejected:0,weakRays:0,unsupported:0,suppressed:0,proposals:0,impactPrior:0,impactProposals:0,impactAccepted:0,jointPaired:0,jointAmbiguous:0,jointIncompatible:0,jointRescued:0,activeAttempts:0,activeProposals:0,activeAccepted:0,activePartial:0,activeHandoff:0,activeSubFour:0,activeNoPlan:0},journal=[];
 let state=null,cursor=0,previousEnd=-Infinity;
 function advance(end){
  while(cursor<rows.length&&rows[cursor].t<=end){
   const f=rows[cursor++];state=tr.step(f);
   for(const r of f.rayEvidence){
    const c=models.get(r.camera),xy=c?.projectDirection(r.direction);if(!xy)continue;
    const h=history.get(r.camera)??[];
    if(r.provenance==='input_ray')strongAt.set(r.camera,f.t);
    h.push({t:f.t,xy});history.set(r.camera,h.filter(x=>f.t-x.t<=.15).slice(-12));
   }
  }
 }
 for(const block of blocks){
  const t0=block[0].frames[0].t,t1=block[0].frames.at(-1).t;
  if(t0<=previousEnd)throw Error('overlapping feedback batches');
  advance(t0-1e-9);previousEnd=t1;
  const pending=[];
  for(const b of block){
   const cam=models.get(b.camera),h=history.get(b.camera)??[];
   // No indefinite self-reinforcement: require recent primary observation
   // of the camera or a recent spatial state anchored by primary rays.
   const lastStrong=strongAt.get(b.camera)??-Infinity;
   const globalStrong=Math.max(-Infinity,...strongAt.values());
   const forecast=immFeedback&&t0-globalStrong<=(awareTracking ? .24 : .18)?tr.forecastWindow(t0,t1,{allowBlind:awareTracking}):[];
   const ps=t0-globalStrong<=.24?priors(cam,forecast,t0-lastStrong<=.24?h:[],t0,t1):[];
   const paths=impactFeedback&&immFeedback&&t0-globalStrong<=.18?tr.forecastImpactPaths(b.frames.map(f=>f.t)):[];
   const impact=impactBank(cam,paths,b.frames,b.roi);
   if(impact.length)diag.impactPrior++;
   diag.impactProposals+=impact.length;
   if(!ps.length&&!impact.length){diag.noPrior++;if(!activeSearch)continue;}
   diag.immPrior+=+ps.some(p=>p.source==='imm');diag.imagePrior+=+ps.some(p=>p.source==='2d_history');
   let proposals=[...proposalBank(ps,b.frames,b.roi),...impact],batch=b,active=false;
   diag.proposals+=proposals.length;
   let hit=proposals.length?detect(b.frames,proposals,{noise:b.noise}):null;
   let alts=jointFeedback&&proposals.length?alternatives(b.frames,proposals,{noise:b.noise}):[];
   if(activeSearch&&!hit&&t0-globalStrong<=.24){
    diag.activeAttempts++;
    const ap=activePlan(cam,calibration,forecast,paths,b);
    if(ap.proposals.length){
     diag.activeProposals+=ap.proposals.length;diag.activePartial+=+ap.partial;diag.activeHandoff+=+ap.handoff;diag.activeSubFour+=+ap.subFour;
     const opt={noise:b.noise,threshold:6,margin:.8};
     const ah=detect(ap.frames,ap.proposals,opt);
     if(ah){batch={...b,frames:ap.frames};proposals=ap.proposals;hit=ah;alts=jointFeedback?alternatives(ap.frames,ap.proposals,opt):[];active=true;}
    }else diag.activeNoPlan++;
   }
   if(!proposals.length){diag.rejected++;continue;}
   pending.push({batch,cam,ps,impact,proposals,hit,alts,active});
  }
  if(jointFeedback)for(const side of [-1,1]){
   const pair=pending.filter(p=>p.cam.side===side&&p.alts.length);
   if(pair.length!==2)continue;
   const [a,b]=pair,q=associate(a,b);
   if(q.status==='paired'){
    diag.jointPaired++;diag.jointRescued+=+!a.hit + +!b.hit;
    [a.hit,b.hit]=q.hits;
   }else{
    if(q.status==='ambiguous')diag.jointAmbiguous++;else diag.jointIncompatible++;
    // Do not publish incompatible stereo observations. Preserve at most
    // one independently unambiguous camera only when its peer is ambiguous.
    if(a.hit&&b.hit){a.hit=null;b.hit=null;}
   }
  }
  for(const item of pending){
   const {batch:b,cam,ps,impact,proposals,hit,active}=item;
   if(!hit){diag.rejected++;continue;}
   diag.accepted++;diag.activeAccepted+=+!!active;diag.impactAccepted+=+(!!hit.p.points&&hit.p.source!=='observability_active');let emitted=0;const k=kernel();
   for(const [i,f] of b.frames.entries()){
    const [x,y]=positionAt(hit.p,f,i,t0),z=response(f,x,y,k,b.noise);
    if(!(z>=2)){diag.unsupported++;continue;}
    const row=rows[index.get(f.t)];
    if(row.rayEvidence.some(r=>r.camera===cam.id||r.side!==cam.side)){diag.suppressed++;continue;}
    const r={...cam.ray(x+b.roi[0],y+b.roi[1]),angularSigma:Math.max(1.5,Math.sqrt(b.frames.length)*.75)/Math.min(cam.fx,cam.fy),provenance:'temporal_pixel_supported',pixelResponse:z,windowScore:hit.score,readyAt:t1,confirmed:false};
    if(!valid(r))throw Error('invalid weak ray');row.rayEvidence.push(r);row.readyAt=Math.max(row.readyAt,t1);diag.weakRays++;emitted++;
   }
   journal.push({camera:cam.id,start:t0,readyAt:t1,priorSources:[...new Set([...ps.map(p=>p.source),...(impact.length?['imm_impact_path']:[]),...(active?['observability_active']:[])])],selectedMode:hit.p.mode??'linear',proposals:proposals.length,emitted});
  }
  advance(t1);
 }
 advance(Infinity);
 const retrospectiveResult=retrospective?require('./retrospective-pixels').recover({frames,models,calibration,pixelBatches,baseRows:rows,...(typeof retrospective==='object'?{lag:retrospective.lag??.5}: {})}):null;
 return {rows,diagnostics:diag,journal,...(retrospective?{retrospective:retrospectiveResult}:{}),confirmed:false,identityCertified:false};
}
module.exports={runFeedbackPixels,cameraModel,imagePrior,proposalBank,impactBank};
