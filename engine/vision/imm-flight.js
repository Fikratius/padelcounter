'use strict';
// Event-conditioned Gaussian-sum tracker (IMM-style, not moment-mixed IMM).
// Keep alternative impact histories separate; never average across surfaces.
// No branch is a verified physical contact or a scoring witness.
const {predict,tangentUpdate,uncertainty,ray,valid,inCourt,uniqueStereo}=require('./ray-flight');
const {fitRecentTemporal}=require('./temporal-ray');
const {splitDepth,mixtureSummary}=require('./depth-mixture');
const {assess,missingPenalty,diverseOrder}=require('./observability');
const {surfaceKinds}=require('./court-surface');
const norm=a=>Math.hypot(...a),sub=(a,b)=>a.map((x,i)=>x-b[i]);
const R=.0325,G=9.81;
const modes=['flight','floor','glass','net','racket'];
const surfaceId=(kind,axis,bound)=>kind+':'+axis+':'+bound;
function roots(p,v,a,b,dt,tol){
 const c=p-b;
 if(Math.abs(a)<1e-10)return Math.abs(v)>1e-8?[(-c)/v].filter(t=>t>=-tol&&t<=dt+tol):[];
 const d=v*v-2*a*c;if(d<0)return [];
 return [(-v-Math.sqrt(d))/a,(-v+Math.sqrt(d))/a].filter(t=>t>=-tol&&t<=dt+tol);
}
function collision(s,dt,axis,bound,kind,coeff,noise,t,topology=false){
 const a=axis===2?-G:0,velocity=s.x[axis+3];
 const tau=roots(s.x[axis],velocity,a,bound,dt,.012).sort((a,b)=>Math.abs(a-dt/2)-Math.abs(b-dt/2))[0];
 if(tau===undefined)return null;
 const h=Math.max(0,Math.min(dt,tau)),at=predict(s,h,noise);
 if(kind==='floor'&&at.x[5]>=-.5)return null;
 if((kind==='glass'||kind==='fence')&&((bound<1&&at.x[axis+3]>=-1)||(bound>9&&at.x[axis+3]<=1)))return null;
 if(!topology&&kind==='glass'&&(at.x[2]<R||at.x[2]>3||at.x[0]<-.05||at.x[0]>10.05||at.x[1]<-.05||at.x[1]>20.05))return null;
 // Side walls are glass only in the end zones of the nominal court;
 // the precise enclosure must eventually come from court calibration.
 if(!topology&&kind==='glass'&&axis===0&&at.x[1]>4&&at.x[1]<16)return null;
 if(topology&&(kind==='glass'||kind==='fence')&&!surfaceKinds(axis,at.x.slice(0,3)).includes(kind))return null;
 if(kind==='net'&&(at.x[2]<R||at.x[2]>.88+R||at.x[0]<0||at.x[0]>10||Math.abs(at.x[4])<1))return null;
 at.x[axis]=bound;
 const scale=[1,1,1,1,1,1];scale[axis+3]=-coeff;
 at.x[axis+3]*=-coeff;
 // Mesh has variable restitution and tangential deflection. Broad
 // heuristic priors, not measured material parameters.
 if(kind==='fence'){for(let j=0;j<3;j++)if(j!==axis){at.x[j+3]*=.72;scale[j+3]=.72;}}
 if(kind==='net'){at.x[3]*=.65;at.x[5]*=.7;scale[3]=.65;scale[5]=.7;}
 at.P=at.P.map((row,i)=>row.map((v,j)=>v*scale[i]*scale[j]));
 // Uncertain impact time, restitution, and surface; do not zero depth variance.
 for(let i=0;i<6;i++)at.P[i][i]+=i<3?.0025:(kind==='fence'?9:kind==='net'?4:1.5);
 return {...predict(at,dt-h,noise),mode:kind,eventSupport:0,event:{kind,surfaceId:surfaceId(kind,axis,bound),t:t-dt+h,xyz:at.x.slice(0,3),confirmed:false},logWeight:s.logWeight-2.2};
}
function branches(s,dt,t,noise,racketContext,{rapidSurfaceTransitions=false,courtTopology=false}={}){
 const p={...predict(s,dt,noise),mode:s.mode,logWeight:s.logWeight-.015};
 const out=[p];
 const refractory=!!(s.event&&t-s.event.t<.09);
 if(refractory&&!rapidSurfaceTransitions)return out;
 const surfaces=[[2,R,'floor',[.55,.7,.82]],[0,R,'glass',[.55,.75]],[0,10-R,'glass',[.55,.75]],[1,R,'glass',[.55,.75]],[1,20-R,'glass',[.55,.75]],[1,10,'net',[.1,.35,.55]]];
 if(courtTopology)for(const [axis,bound] of [[0,R],[0,10-R],[1,R],[1,20-R]])surfaces.push([axis,bound,'fence',[.2,.45,.7]]);
 for(const [axis,bound,kind,coeffs] of surfaces){
  // Preserve a distinct surface event within the old refractory interval.
  // Same surface (or unknown provenance) still obeys the suppression gate.
  // No claim of simultaneous impact: a separate corner model is required.
  if(refractory&&(!s.event.surfaceId||s.event.surfaceId===surfaceId(kind,axis,bound)))continue;
  for(const c of coeffs){
   const q=collision(s,dt,axis,bound,kind,c,noise,t,courtTopology);
   if(q&&(!s.event||q.event.t>s.event.t+.003))out.push(q);
  }
 }
 // Racket mode needs independent observed racket context, not a velocity
 // reversal or player proximity. It is an uncertain impulse, not a contact.
 if(!refractory&&racketContext?.observed===true&&Array.isArray(racketContext.xyz)&&racketContext.xyz.length===3&&racketContext.xyz.every(Number.isFinite)&&Number.isFinite(racketContext.t)&&Math.abs(racketContext.t-t)<=.025&&norm(sub(p.x.slice(0,3),racketContext.xyz))<=.45){
  const q={...p,x:p.x.slice(),P:p.P.map(row=>row.slice()),mode:'racket',eventSupport:0,event:{kind:'racket',t,xyz:p.x.slice(0,3),confirmed:false},logWeight:s.logWeight-3};
  for(let i=3;i<6;i++)q.P[i][i]+=100;
  out.push(q);
 }
 return out;
}
function likelihood(q){return -.5*(q.nis+q.innovationLogDet);}
function update(p,raw,stereo,t){
 if(stereo){
  const a=ray(stereo.rays[0]),b=ray(stereo.rays[1]);
  const u=tangentUpdate(p,a),v=u&&tangentUpdate(u,b);
  if(!v||norm(sub(v.x.slice(0,3),stereo.xyz))>Math.max(.15,3*stereo.sigma))return null;
  return {...v,logWeight:p.logWeight+likelihood(u)+likelihood(v),stereoT:t,measurementT:t,status:'stereo',temporalAnchor:false,eventSupport:(p.eventSupport??0)+ +(!!p.event&&t>p.event.t+1e-8)};
 }
 if(raw.length===1){
  const r=ray(raw[0]),v=tangentUpdate(p,{...r,angularSigma:r.angularSigma*1.5});
  if(!v||(r.side!==0&&Math.sign(v.x[1]-10)!==r.side&&Math.abs(v.x[1]-10)>.12))return null;
  return {...v,logWeight:p.logWeight+likelihood(v),measurementT:t,status:'mono',eventSupport:(p.eventSupport??0)+ +(!!p.event&&t>p.event.t+1e-8)};
 }
 return {...p,status:'coast'};
}
function createIMMFlightTracker({maxStereoAge=.18,maxGap=.12,maxSigma=.45,accelNoise=3,beam=24,temporal=false,depthMixture=false,maxDepthAge=.55,maxBranchSigma=.65,depthAgeOnly=false,observability=false,maxBlindGap=.24}={}){
 let states=[],seed=null,last=-Infinity,id=0,history=[];
 if(observability&&(!(maxBlindGap>=maxGap&&maxBlindGap<=.30)||beam<6))throw Error('invalid observability limits');
 const diag={blindRetentions:0,negativeEvidenceUpdates:0,diversityFrames:0};
 if((depthMixture||depthAgeOnly)&&(!(maxDepthAge>=maxStereoAge&&maxDepthAge<=.8)||!(maxBranchSigma>=maxSigma&&maxBranchSigma<=1)||beam<6))throw Error('invalid depth mixture limits');
 function empty(t,status){return {t,status,confirmed:false,identityCertified:false,hypotheses:[]};}
 function start(t,q){
  if(!q){
   const f=temporal?fitRecentTemporal(history,{maxSigma}):null;
   if(!f)return empty(t,'uninitialized');
   states=[{id:++id,x:f.x,P:f.P,stereoT:t,measurementT:t,logWeight:0,mode:'flight',event:null,status:'temporal',temporalAnchor:true}];seed=null;
   return output(t,states,[]);
  }
  if(!seed||t-seed.t>.10){seed={t,...q};return empty(t,'seeding');}
  const dt=t-seed.t,v=q.xyz.map((x,i)=>(x-seed.xyz[i])/dt-(i===2?G*dt/2:0));
  if(norm(v)>45){seed={t,...q};return empty(t,'seeding');}
  const sp=Math.max(.012,q.sigma),sv=Math.max(1,Math.hypot(sp,seed.sigma)/dt);
  const P=Array.from({length:6},()=>Array(6).fill(0));
  for(let i=0;i<3;i++){P[i][i]=sp**2;P[i+3][i+3]=sv**2+sp**2/dt**2;P[i][i+3]=P[i+3][i]=sp**2/dt;}
  states=[{id:++id,x:q.xyz.concat(v),P,stereoT:t,measurementT:t,logWeight:0,mode:'flight',event:null,status:'stereo'}];seed=null;
  return output(t,states,[]);
 }
 function output(t,ss,raw){
  const best=ss[0],r=raw.length===1?ray(raw[0]):null,u=uncertainty(best,r);
  const hs=ss.map(s=>({mode:s.mode,xyz:s.x.slice(0,3),velocity:s.x.slice(3),weight:Math.exp(s.logWeight),event:s.event,...(depthMixture?{depthFamily:s.depthFamily??'unsplit',positionSigma:uncertainty(s).maxSigma}:{}),confirmed:false}));
  const mix=depthMixture?mixtureSummary(ss,raw):null;
  const visibility=observability?assess(best.x,best.P):null;
  const competing=!!(mix&&(mix.spread>.25||mix.maxSigma>maxSigma))||ss.some(s=>s!==best&&s.logWeight>=best.logWeight-2&&norm(sub(s.x.slice(0,3),best.x.slice(0,3)))>.18);
  const modeWeights=Object.fromEntries(modes.map(m=>[m,ss.filter(s=>s.mode===m).reduce((a,s)=>a+Math.exp(s.logWeight),0)]));
  const ambiguousEvent=ss.some(s=>s!==best&&s.logWeight>=best.logWeight-2&&(s.event?.kind??null)!==(best.event?.kind??null));
  // No point estimate when comparable physical paths diverge.
  return {t,status:competing?'ambiguous':best.status,trackId:best.id,...(!competing?{xyz:best.x.slice(0,3),velocity:best.x.slice(3)}:{}),...u,...(mix?{covariance:mix.covariance,maxSigma:mix.maxSigma,depthSigma:mix.depthSigma,depthMixture:mix,depthAmbiguous:competing}:{}),
   mode:best.mode,modeWeights,eventHypothesis:(depthMixture&&competing)||ambiguousEvent||!(best.eventSupport>=2)||modeWeights[best.mode]<.6?null:best.event,ambiguousEvent,hypotheses:hs,
   stereoAge:best.temporalAnchor?null:t-best.stereoT,anchorAge:t-best.stereoT,measurementAge:t-best.measurementT,
   observed:!competing&&best.status==='stereo',stereoObserved:!competing&&best.status==='stereo',rayObserved:!competing&&['mono','weak_stereo','temporal'].includes(best.status),temporalAnchor:!!best.temporalAnchor,
   predicted:best.status==='coast',modelAssisted:true,confirmed:false,identityCertified:false,...(visibility?{observability:visibility,observabilityStats:{...diag}}:{})};
 }
 function step(f){
  const t=f.t,dt=t-last;if(!Number.isFinite(t)||dt<=0)throw Error('nonmonotonic clock');last=t;
  const raw=f.rayEvidence??[];if(!Array.isArray(raw)||raw.length>8||raw.some(r=>!valid(r)))throw Error('invalid rays');
  const q=uniqueStereo(raw);
  history.push({t,rayEvidence:raw});history=history.filter(f=>t-f.t<=.28+1e-8);
  states=states.filter(s=>{
   if(dt>maxGap+1e-8||t-s.stereoT>((depthMixture||depthAgeOnly)?maxDepthAge:maxStereoAge)+1e-8)return false;
   if(t-s.measurementT<=maxGap+1e-8)return true;
   if(!observability||t-s.measurementT>maxBlindGap+1e-8)return false;
   const p=predict(s,dt,accelNoise),a=assess(p.x,p.P);
   // Returning rays still have to pass the normal innovation test.
   if(raw.length?!(s.status==='coast'&&s.blindCoast===true):!a.weakAny)return false;
   diag.blindRetentions++;return true;
  });
  if(!states.length)return start(t,q);
  let next=[];
  for(const s of states)for(const p0 of branches(s,dt,t,accelNoise,f.racketContext))for(const p of (depthMixture&&!q&&raw.length===1&&(!s.depthSplitT||t-s.depthSplitT>=.15)&&s.status!=='coast'?splitDepth(p0,raw[0],t,{maxSigma:maxBranchSigma}):[p0])){
   let v=update(p,raw,q,t);
   // Two weak rays may update an existing spatial hypothesis without
   // promoting them to a standalone stereo observation or resetting its age.
   if(temporal&&!q&&raw.length===2&&raw[0].camera!==raw[1].camera&&raw[0].side===raw[1].side){
    const a=ray(raw[0]),b=ray(raw[1]),u=tangentUpdate(p,a),w=u&&tangentUpdate(u,b);
    if(w&&(a.side===0||Math.sign(w.x[1]-10)===a.side||Math.abs(w.x[1]-10)<.12))v={...w,status:'weak_stereo',measurementT:t,logWeight:p.logWeight+likelihood(u)+likelihood(w),eventSupport:(p.eventSupport??0)+ +(!!p.event&&t>p.event.t+1e-8)};
    else v=null;
   }
   // Rejected single-ray measurement remains a coast, never a new observation.
   if(!v&&!q)v={...p,status:'coast',logWeight:p.logWeight-4};
   if(depthMixture&&v?.status==='mono'&&raw.length===1){const r=ray(raw[0]),d=r.direction.reduce((a,x,i)=>a+x*(p.x[i]-r.origin[i]),0);if(d>.045)v={...v,logWeight:v.logWeight+2*Math.log(d)};}
   if(v&&inCourt(v.x)&&norm(v.x.slice(3))<=45&&(v.status==='stereo'||uncertainty(v).maxSigma<=((depthMixture||depthAgeOnly)?maxBranchSigma:maxSigma))){
    if(observability){const a=assess(v.x,v.P);v={...v,blindCoast:v.status==='coast'&&a.weakAny};if(v.status==='coast'){const penalty=missingPenalty(a,f,dt);if(penalty){v.logWeight-=penalty;diag.negativeEvidenceUpdates++;}}}
    next.push(v);
   }
  }
  if(!next.length){states=[];seed=null;return start(t,q);}
  next.sort((a,b)=>b.logWeight-a.logWeight);
  const kept=[];
  const weak=observability&&assess(next[0].x,next[0].P).weakStereo;
  const pool=weak?diverseOrder(next.filter(s=>s.logWeight>=next[0].logWeight-12),beam):next;
  if(weak)diag.diversityFrames++;
  for(const s of pool){
   if(s.logWeight<next[0].logWeight-12)continue;
   if(kept.some(k=>k.mode===s.mode&&(!depthMixture||k.depthFamily===s.depthFamily)&&norm(sub(k.x,s.x))<.08&&Math.abs((k.event?.t??0)-(s.event?.t??0))<.02))continue;
   kept.push(s);if(kept.length>=beam)break;
  }
  const max=kept[0].logWeight,logZ=max+Math.log(kept.reduce((n,s)=>n+Math.exp(s.logWeight-max),0));
  states=kept.map(s=>({...s,logWeight:s.logWeight-logZ}));
  return output(t,states,raw);
 }
 // A contact-conditioned model can seed an otherwise uninitialized
 // research tracker at the current clock. It never replaces measured state.
 function seedGlassModel({t,xyz,velocity,positionSigma,velocitySigma}={}){
  if(t!==last||states.length||!Array.isArray(xyz)||xyz.length!==3||!xyz.every(Number.isFinite)||!Array.isArray(velocity)||velocity.length!==3||!velocity.every(Number.isFinite)||!inCourt(xyz)||norm(velocity)>45||!(positionSigma>0&&positionSigma<=maxSigma)||!(velocitySigma>0&&velocitySigma<=10))return null;
  const P=Array.from({length:6},(_,i)=>Array.from({length:6},(_,j)=>i===j?(i<3?positionSigma**2:velocitySigma**2):0));
  states=[{id:++id,x:xyz.concat(velocity),P,stereoT:t,measurementT:t,logWeight:0,mode:'glass',event:null,status:'glass_model_seed',temporalAnchor:true}];seed=null;
  return {...output(t,states,[]),observed:false,stereoObserved:false,rayObserved:false,modelAssisted:true,confirmed:false,identityCertified:false};
 }
 // Read-only physical forecasts for image search. Propagate each branch's
 // full covariance; never update the clock, weights or observation history.
 function forecastWindow(t0,t1,{allowBlind=false}={}){
  if(!Number.isFinite(t0)||!Number.isFinite(t1)||!(last<t0&&t0<t1&&t1-last<=.15+1e-8))return [];
  const out=[];
  for(const s of states){
   if(last-s.measurementT>((allowBlind&&observability&&s.blindCoast)?Math.min(maxBlindGap,.18):.08)||last-s.stereoT>((depthMixture||depthAgeOnly)?maxDepthAge:maxStereoAge)||s.logWeight<Math.log(.08))continue;
   for(const a of branches(s,t0-last,t0,accelNoise,null))for(const b of branches(a,t1-t0,t1,accelNoise,null)){
    // The pixel detector fits one linear image segment, not a kink inside
    // the window. Keep pre-window bounce alternatives separate instead.
    if((b.event?.t??-Infinity)>t0+1e-8&&(b.event?.t??Infinity)<=t1+1e-8)continue;
    if(!inCourt(a.x)||!inCourt(b.x)||norm(a.x.slice(3))>45||norm(b.x.slice(3))>45)continue;
    out.push({start:a.x.slice(0,3),end:b.x.slice(0,3),startCov:a.P.slice(0,3).map(r=>r.slice(0,3)),endCov:b.P.slice(0,3).map(r=>r.slice(0,3)),mode:b.mode,weight:Math.exp(b.logWeight),confirmed:false});
   }
  }
  return out.sort((a,b)=>b.weight-a.weight).slice(0,8);
 }
 // Preserve within-window impacts as piecewise ballistic paths. All
 // alternatives are generated from the current state, not future pixels.
 function forecastImpactPaths(times){
  if(!Array.isArray(times)||times.length<3||times.length>15||times.some((t,i)=>!Number.isFinite(t)||t<=last||(i&&t<=times[i-1]))||times.at(-1)-last>.15+1e-8)return [];
  const end=times.at(-1),out=[];
  for(const s of states){
   if(last-s.measurementT>.08||last-s.stereoT>((depthMixture||depthAgeOnly)?maxDepthAge:maxStereoAge)||s.logWeight<Math.log(.08))continue;
   for(const b of branches(s,end-last,end,accelNoise,null)){
    const e=b.event;if(!e||e.t<=last+1e-8||e.t>end||!['floor','glass','net'].includes(e.kind))continue;
    const points=times.map(t=>{
     if(t<=e.t)return predict(s,t-last,accelNoise).x.slice(0,3);
     const d=t-end;return b.x.slice(0,3).map((v,j)=>v+b.x[j+3]*d-(j===2?4.905*d*d:0));
    });
    if(points.some(p=>!inCourt(p)||p[2]<-.015)||norm(b.x.slice(3))>45)continue;
    const startCov=predict(s,times[0]-last,accelNoise).P.slice(0,3).map(r=>r.slice(0,3));
    const endCov=b.P.slice(0,3).map(r=>r.slice(0,3));
    out.push({points,startCov,endCov,event:{...e,confirmed:false},mode:e.kind,weight:Math.exp(b.logWeight),confirmed:false});
   }
  }
  return out.sort((a,b)=>b.weight-a.weight).slice(0,12);
 }
 return {step,seedGlassModel,forecastWindow,forecastImpactPaths,...(observability?{observabilityStats:()=>({...diag})}:{})};
}
module.exports={createIMMFlightTracker,modes,branches};
