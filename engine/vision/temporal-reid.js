'use strict';
// Advisory temporal identity associations; never relabel observations or score.
module.exports=(function moduleBody(){
 const {branches}=require('./imm-flight'),{valid,ray,uniqueStereo,tangentUpdate,uncertainty,inCourt}=require('./ray-flight'),{cameras,project}=require('./observability');
 const norm=x=>Math.hypot(...x),sub=(a,b)=>a.map((v,i)=>v-b[i]),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),eps=1e-8,finite=Number.isFinite;
 const cams=new Map(cameras.map(c=>[c.id,c]));
 const unit=x=>Array.isArray(x)&&x.length===32&&x.every(finite)&&norm(x)>eps?x.map(v=>v/norm(x)):null;
 function measured(f,asOf){
  if(!finite(f.t)||!finite(f.readyAt)||f.readyAt<f.t||f.readyAt>asOf+eps||!Array.isArray(f.rayEvidence)||f.rayEvidence.length<1||f.rayEvidence.length>2)return false;
  return new Set(f.rayEvidence.map(r=>r.camera)).size===f.rayEvidence.length&&f.rayEvidence.every(r=>{
   const c=cams.get(r.camera);
   return c&&valid(r)&&r.side===c.side&&r.side===f.rayEvidence[0].side&&norm(sub(r.origin,c.o))<1e-6&&r.provenance==='input_ray'&&!r.predicted&&finite(r.readyAt)&&r.readyAt>=f.t&&r.readyAt<=f.readyAt+eps&&dot(r.direction,c.f)>0&&Math.abs(dot(r.direction,c.r)/dot(r.direction,c.f))<=Math.tan(55*Math.PI/180)&&Math.abs(r.direction[2]/dot(r.direction,c.f))<=1;
  });
 }
 function descriptors(fs,asOf){
  const ds=[],seen=new Set();
  for(const f of fs)for(const e of f.embeddings??[]){
   const u=unit(e.vector),k=f.t+'/'+e.camera;
   if(!seen.has(k)&&u&&e.pixelSupported===true&&typeof e.modelId==='string'&&e.modelId&&finite(e.readyAt)&&e.readyAt>=f.t&&e.readyAt<=asOf+eps&&f.rayEvidence.some(r=>r.camera===e.camera&&r.observationId===e.observationId&&typeof r.observationId==='string'&&r.observationId)){ds.push({...e,u,t:f.t});seen.add(k);}
  }
  return ds;
 }
 const median=a=>a.sort((x,y)=>x-y)[Math.floor(a.length/2)];
 function appearance(a,b,asOf,crossCameraValidated){
  const A=descriptors(a,asOf),B=descriptors(b,asOf),matches=[];
  for(const t of new Set(B.map(e=>e.t))){
   const same=[],cross=[];
   for(const q of B.filter(e=>e.t===t))for(const p of A)if(q.modelId===p.modelId){
    if(q.camera===p.camera)same.push(dot(p.u,q.u));else if(crossCameraValidated)cross.push(dot(p.u,q.u));
   }
   const v=same.length?same:cross;if(v.length)matches.push(median(v));
  }
  return {similarity:matches.length>=2?median(matches):null,frames:matches.length,available:matches.length>=2};
 }
 function seed(fs){
  const ss=fs.map(f=>({t:f.t,q:uniqueStereo(f.rayEvidence)})).filter(f=>f.q);
  if(ss.length<3||ss.at(-1).t!==fs.at(-1).t||ss.at(-1).t-ss[0].t<.025||ss.at(-1).t-ss[0].t>.16)return null;
  const t=ss.at(-1).t,p=ss.at(-1).q.xyz,a=ss[0],dt=t-a.t,v=p.map((x,i)=>(x-a.q.xyz[i])/dt-(i===2?4.905*dt:0));
  if(norm(v)>45||ss.some(s=>norm(sub(s.q.xyz,p.map((x,i)=>x+v[i]*(s.t-t)-(i===2?4.905*(s.t-t)**2:0))))>Math.max(.06,3*s.q.sigma)))return null;
  const sp=Math.max(.015,ss.at(-1).q.sigma),sv=Math.max(.5,Math.hypot(sp,a.q.sigma)/dt);
  if(sv>5)return null;
  return {t,x:p.concat(v),P:Array.from({length:6},(_,i)=>Array.from({length:6},(_,j)=>i===j?(i<3?sp**2:sv**2):0)),mode:'flight',event:null,logWeight:0,cost:0};
 }
 function prune(ss,beam){
  const out=[];ss.sort((a,b)=>a.cost-b.cost);
  for(const s of ss){if(out.some(q=>q.mode===s.mode&&norm(sub(q.x,s.x))<.055))continue;out.push(s);if(out.length>=beam)break;}return out;
 }
 function advance(states,t,dt,context,beam){
  const next=[],observed=context.filter(q=>q.observed===true&&finite(q.t)&&finite(q.readyAt)&&q.readyAt>=q.t&&q.readyAt<=t+eps&&Math.abs(q.t-t)<=.025&&Array.isArray(q.xyz)&&q.xyz.length===3&&q.xyz.every(finite));
  for(const s of states)for(const q of branches(s,dt,t,2,observed.length===1?observed[0]:null)){
   if(!inCourt(q.x)||q.x[2]<-.015||norm(q.x.slice(3))>45||uncertainty(q).maxSigma>1.2)continue;
   const changed=q.event?.t!==s.event?.t;
   next.push({...q,t,cost:s.cost+(changed?1.5:0),handoff:s.handoff||Math.sign(s.x[1]-10)!==Math.sign(q.x[1]-10)});
  }
  return prune(next,beam);
 }
 function fit(s,fs,context,beam){
  let states=[s],last=s.t,stereo=0,rayCount=0;
  for(const f of fs){
   const dt=f.t-last;if(dt<=0)return null;const n=Math.ceil(dt/.015);
   for(let i=1;i<=n;i++){states=advance(states,last+i*dt/n,dt/n,context,beam);if(!states.length)return null;}
   const q=uniqueStereo(f.rayEvidence);stereo+=+!!q;rayCount+=f.rayEvidence.length;
   const next=[];
   for(const p of states){
    if(f.rayEvidence.some(r=>{const c=cams.get(r.camera),g=project(c,p.x);return !g.inFrame||g.tape||Math.sign(p.x[1]-10)!==c.side;}))continue;
    let v=p,cost=p.cost;
    for(const r of f.rayEvidence){v=tangentUpdate(v,ray(r),9.21);if(!v)break;cost+=v.nis;}
    if(!v||!inCourt(v.x)||norm(v.x.slice(3))>45||q&&norm(sub(v.x.slice(0,3),q.xyz))>Math.max(.10,3*q.sigma))continue;
    next.push({...v,cost,mode:p.mode,event:p.event,handoff:p.handoff,t:f.t});
   }
   states=prune(next,beam);if(!states.length)return null;last=f.t;
  }
  const p=states[0];return {cost:p.cost/rayCount,mode:p.mode,event:p.event,handoff:!!p.handoff,stereo,rayCount,maxSigma:uncertainty(p).maxSigma,physicalAlternatives:states.slice(0,6).map(q=>({mode:q.mode,event:q.event,cost:q.cost/rayCount,confirmed:false}))};
 }
 function associate({anchor,candidates,asOf,context=[],crossCameraValidated=false},{maxGap=.5,beam=24,margin=.5}={}){
  if(!finite(asOf)||!(maxGap>=.15&&maxGap<=.5)||!Number.isInteger(beam)||beam<6||beam>48||!(margin>0)||!Array.isArray(candidates)||candidates.length>16)throw Error('invalid reid limits');
  const end=(status,extra={})=>({status,...extra,confirmed:false,identityCertified:false,scoreEligible:false});
  const ordered=fs=>Array.isArray(fs)&&fs.length>=3&&fs.length<=12&&fs.every((f,i)=>measured(f,asOf)&&(!i||f.t>fs[i-1].t&&f.t-fs[i-1].t<=.05+eps));
  if(!anchor||!ordered(anchor.frames)||typeof anchor.id!=='string')return end('insufficient_anchor');
  const s=seed(anchor.frames);if(!s)return end('insufficient_anchor');
  if(new Set(candidates.map(c=>c.id)).size!==candidates.length)throw Error('duplicate candidate id');
  const out=[];
  for(const c of candidates){
   if(typeof c.id!=='string'||!ordered(c.frames)||c.frames[0].t<=s.t||c.frames[0].t-s.t>maxGap+eps||c.frames.at(-1).t-c.frames[0].t>.16)continue;
   const p=fit(s,c.frames,context.filter(q=>q.readyAt<=asOf),beam);if(!p)continue;
   const a=appearance(anchor.frames,c.frames,asOf,crossCameraValidated);
   // No appearance cue can rescue physically rejected rays. Missing
   // descriptors are neutral, not negative evidence; never certify a link.
   const score=p.cost+(a.available?2*(1-a.similarity):0);
   out.push({candidateId:c.id,gap:c.frames[0].t-s.t,...p,appearance:a,score,readyAt:asOf,confirmed:false,identityCertified:false,scoreEligible:false});
  }
  out.sort((a,b)=>a.score-b.score);
  if(!out.length)return end('unresolved',{alternatives:[]});
  const top=out[0],rival=out[1];
  if(rival&&rival.score-top.score<margin)return end('ambiguous',{alternatives:out});
  if(!top.appearance.available||top.appearance.similarity<.65||top.stereo<2||top.maxSigma>.45)return end('provisional_physics',{alternatives:out,leadingCandidateId:top.candidateId});
  return end('linked_hypothesis',{anchorId:anchor.id,candidateId:top.candidateId,readyAt:asOf,alternatives:out});
 }
 return {associate};
})();
