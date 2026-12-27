'use strict';
// Bounded neural-physical multiple-hypothesis tracker. Research only.
module.exports=(function moduleBody(){
 const physics=require('./padel-physics');
 const {branches}=require('./imm-flight'),{valid,ray,uniqueStereo,tangentUpdate,uncertainty,inCourt}=require('./ray-flight'),{cameras,camerasForMount,project}=require('./observability'),{associate}=require('./temporal-reid');
 const norm=x=>Math.hypot(...x),sub=(a,b)=>a.map((v,i)=>v-b[i]),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),eps=1e-8,finite=Number.isFinite,clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
 const normalized=x=>Array.isArray(x)&&x.length===32&&x.every(finite)&&norm(x)>eps?x.map(v=>v/norm(x)):null;
 function admissible(r,t,asOf,cm){
  const c=cm.get(r.camera);
  if(!c||!valid(r)||r.side!==c.side||norm(sub(r.origin,c.o))>1e-6||r.predicted||r.provenance!=='input_ray'||typeof r.observationId!=='string'||!r.observationId||!finite(r.readyAt)||r.readyAt<t-eps||r.readyAt>asOf+eps)return false;
  const d=dot(r.direction,c.f);
  return d>.001&&Math.abs(dot(r.direction,c.r)/d)<=Math.tan(55*Math.PI/180)&&Math.abs(r.direction[2]/d)<=1;
 }
 function cue(r,t,asOf){
  const a=r.appearance;
  if(!a||a.pixelSupported!==true||a.observationId!==r.observationId||!finite(a.readyAt)||a.readyAt<t-eps||a.readyAt>asOf+eps||typeof a.modelId!=='string'||!a.modelId||!finite(a.score)||a.score<0||a.score>1)return null;
  return {score:a.score,modelId:a.modelId,vector:normalized(a.vector)};
 }
 function visible(p,r,cm){const q=project(cm.get(r.camera),p);return q.inFrame&&!q.tape&&Math.sign(p[1]-10)===r.side;}
 function hypotheses(raw,allowOutside=false,cm){
  const out=raw.map(r=>({rs:[r],q:null}));
  for(let i=0;i<raw.length;i++)for(let j=i+1;j<raw.length;j++){
   const a=raw[i],b=raw[j];if(a.side!==b.side||a.camera===b.camera||((a.sourceHypothesisId!==undefined||b.sourceHypothesisId!==undefined)&&a.sourceHypothesisId!==b.sourceHypothesisId))continue;
   const q=uniqueStereo([a,b],{allowOutside});if(q&&[a,b].every(r=>visible(q.xyz,r,cm)))out.push({rs:[a,b],q});
  }return out;
 }
 function run(frames,{asOf,beam=24,maxGap=.5,neuralWeight=.8,embeddingWeight=.25,margin=.5,maxPerCamera=8,maxFrames=300,context=[],reidRequests=[],lag=.5,retainStereoSeeds=false,seedWindow=.10,offlineRevisions=false,sourcePriorWeight=0,rapidSurfaceTransitions=false,courtTopology=false,advancedPhysics=false,courtGeometry={},mountSide=0,mountGap=.015,mountDepth=.06}={},carry=null){
  if(!Array.isArray(frames)||!finite(asOf)||!Number.isInteger(beam)||beam<6||beam>48||!(maxGap>=.15&&maxGap<=.5)||!(neuralWeight>=0&&neuralWeight<=2)||!(embeddingWeight>=0&&embeddingWeight<=1)||!(margin>0)||!Number.isInteger(maxPerCamera)||maxPerCamera<2||maxPerCamera>12||!Number.isInteger(maxFrames)||maxFrames<4||maxFrames>1000||frames.length>maxFrames||frames.some((f,i)=>!finite(f.t)||(i&&f.t<=frames[i-1].t)))throw Error('invalid neural MHT limits or clock');
  if(!finite(seedWindow)||seedWindow<.10||seedWindow>.25)throw Error('invalid seed window');
  if(!finite(sourcePriorWeight)||sourcePriorWeight<0||sourcePriorWeight>1)throw Error("invalid source prior weight");
  if(!(lag>=.2&&lag<=.5))throw Error('invalid retrospective lag');
  if(!Array.isArray(reidRequests)||reidRequests.length>32)throw Error('invalid reid requests');
  const rig=camerasForMount(mountSide,mountGap,mountDepth),cm=new Map(rig.map(c=>[c.id,c]));
  let states=carry?.states??[],seeds=carry?.seeds??[],last=carry?.last??null,serial=carry?.serial??0;const rows=[],diag={input:0,available:0,stereoPairs:0,branches:0,neuralCues:0,embeddingCues:0,pruned:0,overflows:0,retainedStereoSeedStarts:0,sourcePriorUses:0};
  const within=p=>advancedPhysics?physics.envelope(p):inCourt(p);
  const neutral=(t,status)=>({t,readyAt:asOf,status,selected:null,alternatives:[],confirmed:false,identityCertified:false,scoreEligible:false});
  function rank(ss){
   ss.sort((a,b)=>b.rank-a.rank);const keep=[],seen=new Set(),families=new Set();
   const add=s=>{const key=s.id+'/'+s.mode+'/'+(s.spinMode??'')+'/'+s.path.slice(-4).map(q=>q.ids.join(',')).join('/')+'/'+s.x.map(x=>Math.round(x*20)).join(',');if(seen.has(key)||keep.length>=beam)return;seen.add(key);keep.push(s);};
   for(const s of ss){const k=s.mode+'/'+(s.spinMode??'')+'/'+s.path.at(-1)?.ids.join(',')+'/'+Math.round(s.x[1]*2);if(!families.has(k)){families.add(k);add(s);}if(keep.length>=Math.floor(beam/2))break;}
   for(const s of ss)add(s);diag.pruned+=Math.max(0,ss.length-keep.length);return keep.sort((a,b)=>b.rank-a.rank);
  }
  function evidence(rs,t,previous,prior){
   let value=0;const bank={...previous};
   for(const r of rs){const a=cue(r,t,asOf);if(!a)continue;diag.neuralCues++;
    // bounded soft score, no hard classifier threshold; same camera
    // descriptor only, never compare different model folds or cameras.
    value+=neuralWeight*clamp(Math.log(clamp(a.score,.02,.98)/(1-clamp(a.score,.02,.98))),-2,2);
    const old=previous[r.camera];if(old&&old.modelId===a.modelId&&old.vector&&a.vector&&t-old.t<=maxGap){value+=embeddingWeight*clamp(dot(old.vector,a.vector),-1,1);diag.embeddingCues++;}
    if(a.vector&&a.score>=.5)bank[r.camera]={modelId:a.modelId,vector:a.vector,t};
   }
   // Shared source hypothesis prior, once per branch, never per virtual camera.
   // Source evidence cannot create rays or certify identity.
   if(rs.some(r=>r.sourceHypothesisId!==undefined)){const id=rs[0].sourceHypothesisId;prior=rs.every(r=>r.sourceHypothesisId===id)?rs[0].sourceNeuralPrior:null;}
   if(sourcePriorWeight>0&&rs.length&&prior?.kind==='archived_source_pair_prior'&&prior.certified===false&&finite(prior.readyAt)&&prior.readyAt>=t-eps&&prior.readyAt<=asOf+eps&&Array.isArray(prior.sources)&&prior.sources.length===2&&new Set(prior.sources.map(q=>q.camera)).size===2&&prior.sources.every(q=>['panasonic','gopro'].includes(q.camera)&&Number.isInteger(q.frame)&&Number.isInteger(q.index)&&finite(q.score)&&q.score>=0&&q.score<=1)&&finite(prior.score)&&Math.abs(prior.score-(prior.sources[0].score+prior.sources[1].score)/2)<1e-8){
    const p=clamp(prior.score,.02,.98);value+=sourcePriorWeight*clamp(Math.log(p/(1-p)),-2,2);diag.sourcePriorUses++;
   }
   return {value,bank};
  }
  const entry=(t,rs)=>({t,ids:rs.map(r=>r.observationId).sort(),cameras:rs.map(r=>r.camera),observed:rs.length>0,confirmed:false});
  for(const f of frames){
   if(f.t>asOf+eps)break;const t=f.t,raw=f.candidates??[];
   if(last!==null&&t<=last)throw Error('nonmonotonic continuous MHT clock');
   if(!Array.isArray(raw))throw Error('invalid candidates');
   diag.input+=raw.length;
   const available=raw.filter(r=>admissible(r,t,asOf,cm));
   if(new Set(available.map(r=>r.observationId)).size!==available.length)throw Error('duplicate measured id');
   if(rig.some(c=>available.filter(r=>r.camera===c.id).length>maxPerCamera)){diag.overflows++;states=[];seeds=[];last=t;rows.push(neutral(t,'candidate_budget_exceeded'));continue;}
   diag.available+=available.length;const hs=hypotheses(available,advancedPhysics,cm),pairs=hs.filter(h=>h.q);diag.stereoPairs+=pairs.length;
   if(last!==null&&t-last>maxGap){states=[];seeds=[];}
   const next=[];
   // Seed multiple spatial candidates from two measured stereo fixes.
   for(const h of pairs)for(const a of seeds){
    const d=t-a.t;if(d<.008||d>seedWindow)continue;
    const v=h.q.xyz.map((x,i)=>(x-a.q.xyz[i])/d-(i===2?4.905*d:0));if(norm(v)>45)continue;
    const sp=Math.max(.015,h.q.sigma),sv=Math.max(.75,Math.hypot(sp,a.q.sigma)/d);if(sv>20)continue;
    const e=evidence(h.rs,t,a.bank,f.sourceNeuralPrior);
    if(retainStereoSeeds&&last!==null&&a.t<last-eps)diag.retainedStereoSeedStarts++;
    const seeded={id:a.id,x:h.q.xyz.concat(v),P:Array.from({length:6},(_,i)=>Array.from({length:6},(_,j)=>i===j?(i<3?sp**2:sv**2):0)),rank:a.rank+e.value+2,logWeight:0,mode:'flight',event:null,bank:e.bank,path:[a.path,entry(t,h.rs)],lastMeasured:t,lastStereo:t};
    if(advancedPhysics){for(const sp of physics.spinSeeds(v))next.push({...seeded,outside:!inCourt(seeded.x),spin:sp.spin,spinMode:sp.spinMode,rank:seeded.rank-sp.penalty});}
    else next.push(seeded);
   }
   if(last!==null)for(const s of states){
    if(t-s.lastMeasured>maxGap+eps)continue;
    let ps=[s];const n=Math.ceil((t-last)/.015);
    for(let i=1;i<=n;i++){
     const now=last+i*(t-last)/n,dt=(t-last)/n;
     const rk=context.find(q=>q.observed===true&&finite(q.readyAt)&&q.readyAt>=q.t&&q.readyAt<=now&&Math.abs(q.t-now)<=.025&&Array.isArray(q.xyz)&&q.xyz.length===3&&q.xyz.every(finite));
     ps=ps.flatMap(p=>(advancedPhysics?physics.branches(p,dt,now,2,{...courtGeometry,racketContext:rk}):branches(p,dt,now,2,rk,{rapidSurfaceTransitions,courtTopology})).filter(q=>within(q.x)&&q.x[2]>=-.015&&norm(q.x.slice(3))<=45&&uncertainty(q).maxSigma<=1.2).map(q=>({...q,rank:p.rank-(q.event?.t!==p.event?.t?1.5:0)}))).sort((a,b)=>b.rank-a.rank).slice(0,8);
    }
    for(const p of ps){
     // Missing observation is a competing branch, not a synthetic ray.
     next.push({...p,rank:p.rank-1.6*(t-last)/.02,path:[...p.path,entry(t,[])]});
     for(const h of hs){
      if(h.rs.some(r=>!visible(p.x,r,cm)))continue;
      let v=p,nis=0;
      for(const r of h.rs){v=tangentUpdate(v,ray(r),9.21);if(!v)break;nis+=v.nis;}
      if(!v||!within(v.x)||norm(v.x.slice(3))>45||h.q&&norm(sub(v.x.slice(0,3),h.q.xyz))>Math.max(.10,3*h.q.sigma))continue;
      const e=evidence(h.rs,t,p.bank,f.sourceNeuralPrior);
      const rank=p.rank+1.5*h.rs.length-.5*nis+e.value;
      next.push({...v,rank,bank:e.bank,path:[...p.path,entry(t,h.rs)],lastMeasured:t,lastStereo:h.q?t:p.lastStereo});diag.branches++;
     }
    }
   }
   // Retain a bounded seed reserve; input budget overflow is explicit.
   const fresh=pairs.map(h=>{const e=evidence(h.rs,t,{},f.sourceNeuralPrior);return {id:++serial,t,q:h.q,bank:e.bank,rank:e.value,path:entry(t,h.rs)};}).sort((a,b)=>b.rank-a.rank);
   // A missing frame is not proof of ball disappearance. Preserve measured
   // seed pairs for at most 100ms, without inventing rays or linking identity.
   const old=retainStereoSeeds?seeds.filter(a=>t-a.t<=seedWindow+eps).sort((a,b)=>b.t-a.t||b.rank-a.rank):[];
   seeds=[...fresh,...old].slice(0,beam);
   states=rank(next);last=t;
   // Keep bounded retrospective path context, not 73 minutes in each beam state.
   if(carry)for(const s of states){s.path=s.path.filter((q,i)=>q.t>=t-lag-eps||i>=s.path.length-4).slice(-128);}
   if(!states.length){rows.push(neutral(t,seeds.length?'seeding':'unresolved'));continue;}
   const top=states[0],k=top.path.at(-1).ids.join(','),rival=states.find(s=>s.path.at(-1).ids.join(',')!==k);
   const alternatives=states.map(s=>({trackId:s.id,rank:s.rank,mode:s.mode,event:s.event,impactHistory:s.impactHistory??[],spinMode:s.spinMode??null,outside:!!s.outside,xyz:s.x.slice(0,3),velocity:s.x.slice(3),sigma:uncertainty(s).maxSigma,observationIds:s.path.at(-1).ids,observed:s.path.at(-1).observed,confirmed:false,identityCertified:false,scoreEligible:false}));
   const status=rival&&top.rank-rival.rank<margin?'ambiguous':!k?'coast':'hypothesis';
   rows.push({...neutral(t,status),alternatives,selected:status==='hypothesis'?alternatives[0]:null});
  }
  // Existing delayed ReID is advisory and does not create new measurements.
  // Delayed path consensus on actual measured candidate IDs only. This is
  // a bounded revision journal, not a second detection or a new ray.
  const revisions=[];
  if(states.length){
   const best=states[0],plausible=states.filter(s=>best.rank-s.rank<margin),cutoff=(offlineRevisions?last:asOf)-lag;
   const maps=plausible.map(s=>new Map(s.path.map(q=>[q.t,q])));
   for(const f of carry?[...carry.recent,...rows]:rows){
    if(f.t<cutoff-eps||f.t>=last-eps)continue;
    const q=maps[0].get(f.t);if(!q?.ids.length)continue;
    if(!maps.every(m=>m.get(f.t)?.ids.join(',')===q.ids.join(',')))continue;
    if(f.selected?.observationIds.join(',')===q.ids.join(','))continue;
    revisions.push({t:f.t,readyAt:asOf,observationIds:q.ids.slice(),previousObservationIds:f.selected?.observationIds??[],source:'delayed_mht_path_consensus',newMeasurement:false,confirmed:false,identityCertified:false,scoreEligible:false});
   }
  }
  if(carry){carry.states=states;carry.seeds=seeds;carry.last=last;carry.serial=serial;carry.recent=[...carry.recent,...rows.map(f=>({t:f.t,selected:f.selected?{observationIds:f.selected.observationIds.slice()}:null}))].filter(f=>last===null||f.t>=last-lag-eps).slice(-128);}
  const reidentification=reidRequests.filter(q=>finite(q.asOf)&&q.asOf<=asOf).map(q=>associate({...q,context,crossCameraValidated:false}));
  return {rows,revisions,diagnostics:diag,paths:states.map(s=>({trackId:s.id,rank:s.rank,path:s.path,confirmed:false,identityCertified:false,scoreEligible:false})),reidentification,asOf,confirmed:false,identityCertified:false,scoreEligible:false};
 }
 // A single session owns the beam across arbitrary input chunks.
 // Frame-level availability watermarks make partitioning irrelevant; delayed
 // inputs are not retroactively inserted as new rays.
 function createContinuousMHT(options={}){
  const carry={states:[],seeds:[],last:null,serial:0,recent:[]};
  const {asOf:ignored,...opts}=options;
  let watermark=-Infinity,previous=-Infinity,framesProcessed=0;
  const revisionKeys=new Map();
  function push(frames){
   if(!Array.isArray(frames)||!frames.length||frames.length>1000)throw Error('invalid continuous batch');
   let prior=previous;
   for(const f of frames){if(!finite(f.t)||f.t<=prior||!finite(f.readyAt)||f.readyAt<f.t||!Array.isArray(f.candidates))throw Error('invalid continuous frame clock');prior=f.t;}
   const rows=[],revisions=[],diagnostics={};let result=null;
   for(const f of frames){
    watermark=Math.max(watermark,f.readyAt);
    result=run([f],{...opts,asOf:watermark,offlineRevisions:true},carry);
    for(const [k,v] of Object.entries(result.diagnostics))diagnostics[k]=(diagnostics[k]??0)+v;
    rows.push(...result.rows);
    for(const r of result.revisions){
     const key=r.observationIds.join(',');
     if(revisionKeys.get(r.t)!==key){revisionKeys.set(r.t,key);revisions.push(r);}
    }
    for(const t of revisionKeys.keys())if(t<f.t-(opts.lag??.5)-eps)revisionKeys.delete(t);
    previous=f.t;framesProcessed++;
   }
   return {...result,rows,revisions,diagnostics,asOf:watermark,framesProcessed,continuous:true,activeTracks:carry.states.length,retainedPathEntries:carry.states.reduce((n,s)=>n+s.path.length,0)};
  }
  return {push,snapshot:()=>({framesProcessed,last:carry.last,watermark:finite(watermark)?watermark:null,activeTracks:carry.states.length,seedCount:carry.seeds.length,trackSerial:carry.serial,retainedPathEntries:carry.states.reduce((n,s)=>n+s.path.length,0),confirmed:false,identityCertified:false,scoreEligible:false})};
 }
 return {run,createContinuousMHT};
})();
