'use strict';
// Delayed, research-only fusion. Temporal pixels are model-selected weak
// optical evidence, not independent confirmed observations. No scoring output.
const {detect,response,kernel}=require('../vision/temporal-pixel');
const {createIMMFlightTracker}=require('../vision/imm-flight');
const {scanGlassRays}=require('../vision/glass-ray-fit');
const {scanMonoGlass}=require('../vision/mono-glass-fit');
const {audioFeatures,associateAudioInterval}=require('../vision/impact-audio');
const {valid}=require('../vision/ray-flight');
const {runFeedbackPixels}=require('../vision/feedback-pixels');
const {smoothFixedLag}=require('../vision/fixed-lag');
const {reconstruct}=require('../vision/event-history');
const {optimize}=require('../vision/rally-global');
const {associate:associateIdentity}=require('../vision/temporal-reid');
const {run:runNeuralMHT}=require('../vision/neural-physical-mht');
const norm=a=>Math.hypot(...a),dist=(a,b)=>norm(a.map((x,i)=>x-b[i]));
const vec=v=>Array.isArray(v)?v:[v.x,v.y,v.z];
function runMultimodal({frames=[],cameras=[],pixelWindows=[],pixelBatches=[],immFeedback=true,impactFeedback=false,jointFeedback=false,calibration=null,audio=null,immOptions={},glassOptions={},monoGlassResearch=false,fixedLagResearch=false,activeSearch=false,retrospective=false,eventHistory=false,racketContext=[],playerContext=[],globalRally=false,reidRequests=[],neuralMHT=null}={}){
 if(!Array.isArray(frames)||frames.some((f,i)=>!Number.isFinite(f.t)||(i&&f.t<=frames[i-1].t)||(f.rayEvidence??[]).some(r=>!valid(r))))throw Error('invalid multimodal timeline');
 const index=new Map(frames.map((f,i)=>[f.t,i])),by=new Map(cameras.map(c=>[c.id,c]));
 if(by.size!==cameras.length)throw Error('duplicate camera calibration');
 let rows=frames.map(f=>({t:f.t,readyAt:f.t,rayEvidence:(f.rayEvidence??[]).map(r=>({...r,origin:r.origin.slice(),direction:r.direction.slice(),provenance:'input_ray',readyAt:f.t}))}));
 const diagnostics={windows:pixelWindows.length,acceptedWindows:0,rejectedWindows:0,weakRays:0,weakSuppressed:0,unsupportedPixels:0,overlappingWindows:0},ends=new Map();
 if(pixelWindows.length){
  const c=calibration;if(!c||!Number.isInteger(c.width)||!Number.isInteger(c.height)||c.width<=0||c.height<=0||!(c.hfov>0&&c.hfov<180&&c.vfov>0&&c.vfov<180))throw Error('missing pixel calibration');
  const fx=c.width/(2*Math.tan(c.hfov*Math.PI/360)),fy=c.height/(2*Math.tan(c.vfov*Math.PI/360));
  for(const w of [...pixelWindows].sort((a,b)=>a.frames[0].t-b.frames[0].t)){
   const cam=by.get(w.camera),fs=w.frames,roi=w.roi;
   if(!cam||!Array.isArray(fs)||fs.length<3||fs.length>15||!Array.isArray(w.proposals)||!w.proposals.length||w.proposals.length>5000||!Array.isArray(roi)||roi.length!==2||!roi.every(Number.isInteger)||!Number.isFinite(w.noise)||w.noise<=0)throw Error('invalid pixel window');
   if(fs.some(f=>!index.has(f.t)||!Number.isInteger(f.width)||!Number.isInteger(f.height)||roi[0]<0||roi[1]<0||roi[0]+f.width>c.width||roi[1]+f.height>c.height))throw Error('unregistered pixel window');
   const end=fs.at(-1).t;
   // Do not multiply evidence by reusing the same image samples.
   if(fs[0].t<=(ends.get(w.camera)??-Infinity)){diagnostics.overlappingWindows++;continue;}
   ends.set(w.camera,end);
   const o=detect(fs,w.proposals,{noise:w.noise});
   if(!o){diagnostics.rejectedWindows++;continue;}
   diagnostics.acceptedWindows++;
   const k=kernel(),first=fs[0].t;
   for(const f of fs){
    const t=f.t-first,x=o.p.x+o.p.vx*t,y=o.p.y+o.p.vy*t;
    // A trajectory prediction alone is never passed to the ray fitter.
    // Require local actual pixel response at each emitted sample.
    const z=response(f,x,y,k,w.noise);
    if(!(z>=2)){diagnostics.unsupportedPixels++;continue;}
    const row=rows[index.get(f.t)];
    if(row.rayEvidence.some(r=>r.camera===w.camera||r.side!==cam.s)){diagnostics.weakSuppressed++;continue;}
    const u=x+roi[0],v=y+roi[1],h=(u-c.width/2)/fx,vert=(c.height/2-v)/fy;
    const a=vec(cam.forward),b=vec(cam.right),origin=vec(cam.position);
    // Inflate for subpixel uncertainty and correlation across the window.
    const r={camera:w.camera,side:cam.s,origin,direction:[a[0]+h*b[0],a[1]+h*b[1],a[2]+h*b[2]+vert],angularSigma:Math.max(1.5,Math.sqrt(fs.length)*.75)/Math.min(fx,fy),provenance:'temporal_pixel_supported',pixelResponse:z,windowScore:o.score,readyAt:end,confirmed:false};
    if(!valid(r))throw Error('invalid calibrated ray');
    row.rayEvidence.push(r);row.readyAt=Math.max(row.readyAt,end);diagnostics.weakRays++;
   }
  }
 }
 let feedback=null;
 if(pixelBatches.length){
  if(pixelWindows.length)throw Error('choose either causal feedback or supplied pixel proposals');
  feedback=runFeedbackPixels({frames,cameras,calibration,pixelBatches,immOptions,immFeedback,impactFeedback,jointFeedback,activeSearch,retrospective});
  rows=feedback.rows;
  diagnostics.windows=feedback.diagnostics.batches;
  diagnostics.acceptedWindows=feedback.diagnostics.accepted;
  diagnostics.rejectedWindows=feedback.diagnostics.rejected;
  diagnostics.weakRays=feedback.diagnostics.weakRays;
  diagnostics.weakSuppressed=feedback.diagnostics.suppressed;
  diagnostics.unsupportedPixels=feedback.diagnostics.unsupported;
 }
 const imm=createIMMFlightTracker({...immOptions,temporal:true,...(activeSearch?{observability:true,depthMixture:true}:{})});let ready=-Infinity;
 const trajectory=rows.map(f=>{
  ready=Math.max(ready,f.readyAt);
  const o=imm.step(f),weak=f.rayEvidence.some(r=>r.provenance==='temporal_pixel_supported');
  return {...o,readyAt:ready,inputRayCount:f.rayEvidence.length,weakPixelInput:weak,observed:weak?false:o.observed??false,stereoObserved:weak?false:o.stereoObserved??false,confirmed:false,identityCertified:false};
 });
 const fixedLag=fixedLagResearch?smoothFixedLag(rows,typeof fixedLagResearch==='object'?fixedLagResearch:{}):null;
 const glass=scanGlassRays(rows,glassOptions);
 // Time alignment is supplied by caller, never inferred from collision truth.
 const events=Array.isArray(audio?.events)?audio.events.map(e=>({...e,features:e.pcm?audioFeatures(e.pcm,e.hz):e.features??null})).filter(e=>e.observed===true&&Number.isFinite(e.t)&&Number.isFinite(e.readyAt)&&e.readyAt>=e.t&&e.readyAt<=audio.availableThrough):[];
 const monoGlass=monoGlassResearch?(()=>{const m=scanMonoGlass(rows,typeof monoGlassResearch==='object'?monoGlassResearch:{});return {...m,events:m.events.map(e=>{
  const acoustic=audio?.clockCertified===true?associateAudioInterval(e,events,audio):null;
  return {...e,readyAt:acoustic?Math.max(e.readyAt,acoustic.readyAt):e.readyAt,acoustic,depthIdentified:false,immSeedEligible:false,confirmed:false,scoreEligible:false};
 })};})():null;
 const contacts=glass.events.map(e=>{
  const span=glassOptions.arcSpan??.20;
  const support=rows.filter(f=>f.t>=e.t-(glassOptions.maxGap??.24)-span&&f.t<=e.readyAt);
  const opticalReady=Math.max(e.readyAt,...support.map(f=>f.readyAt)),weak=support.flatMap(f=>f.rayEvidence).filter(r=>r.provenance==='temporal_pixel_supported').length;
  // IMM uses the same rays: agreement is diagnostic, not independent evidence.
  const relevant=trajectory.filter(q=>q.readyAt<=opticalReady&&q.eventHypothesis&&Math.abs(q.eventHypothesis.t-e.t)<=.06&&dist(q.eventHypothesis.xyz,e.xyz)<=.35);
  const immStatus=relevant.some(q=>q.eventHypothesis.kind==='glass')?'consistent':relevant.some(q=>q.eventHypothesis.kind!=='glass')?'competing':'unavailable';
  const acoustic=audio?.clockCertified===true?associateAudioInterval(e,events,audio):null;
  const readyAt=acoustic?Math.max(opticalReady,acoustic.readyAt):opticalReady;
  return {...e,opticalReadyAt:opticalReady,readyAt,weakPixelRaysInContext:weak,immStatus,acoustic,classification:acoustic?'geometry_and_acoustic_coincidence':'geometry_only',confirmed:false,identityCertified:false,scoreEligible:false};
 });
 // Second pass: a geometrically supported contact may initialize a separate
 // IMM track only when the full optical fit is available and the tracker has
 // no state. It is not retroactive, and the original trajectory is retained.
 const guided=createIMMFlightTracker({...immOptions,temporal:true,...(activeSearch?{observability:true,depthMixture:true}:{})}),seeded=new Set();let guidedReady=-Infinity;
 const contactGuidedTrajectory=rows.map(f=>{
  guidedReady=Math.max(guidedReady,f.readyAt);
  let o=guided.step(f);
  const candidates=contacts.filter((e,i)=>!seeded.has(i)&&e.opticalReadyAt<=f.t&&f.t-e.opticalReadyAt<=.08);
  if(!o.xyz&&candidates.length===1){
   const e=candidates[0],dt=f.t-e.t,v=e.postVelocity;
   const ts=Math.max(Math.abs(e.t-e.timeInterval[0]),Math.abs(e.timeInterval[1]-e.t));
   if(Array.isArray(v)&&v.length===3&&Number.isFinite(e.velocitySigma?.[1])){
    const xyz=e.xyz.map((x,j)=>x+v[j]*dt-(j===2?4.905*dt*dt:0)),vel=v.map((x,j)=>x-(j===2?9.81*dt:0));
    const ps=e.sigma+dt*e.velocitySigma[1]+norm(vel)*ts;
    const seed=guided.seedGlassModel({t:f.t,xyz,velocity:vel,positionSigma:ps,velocitySigma:e.velocitySigma[1]+9.81*ts});
    if(seed){o=seed;seeded.add(contacts.indexOf(e));}
   }
  }
  return {...o,readyAt:guidedReady,observed:false,stereoObserved:false,confirmed:false,identityCertified:false,modelAssisted:true};
 });
 const globalOptions=typeof globalRally==='object'?globalRally:{};
 if(globalRally&&frames.some(f=>(f.rayEvidence??[]).some(r=>r.predicted||r.provenance&&r.provenance!=='input_ray'||(r.readyAt??f.t)>f.t+1e-8)))throw Error('global research input requires timely primary rays; use standalone optimize for delayed rays');
 const historyOptions={...(typeof eventHistory==='object'?eventHistory:{}),...(globalRally&&Number.isFinite(globalOptions.asOf)?{asOf:globalOptions.asOf}:{})};
 const history=eventHistory||globalRally?reconstruct({rows,trajectory,contacts,fixedLag,retrospective:feedback?.retrospective,racketContext},historyOptions):null;
 const global=globalRally?optimize({history,rows:rows.filter(f=>f.t>=(historyOptions.rallyStart??-Infinity)&&f.t<=(historyOptions.rallyEnd??Infinity)),retrospective:feedback?.retrospective?{revisions:feedback.retrospective.revisions.filter(f=>f.t>=(historyOptions.rallyStart??-Infinity)&&f.t<=(historyOptions.rallyEnd??Infinity))}:null,cameras,calibration,visibilityFrames:frames,racketContext,playerContext}, {...globalOptions,asOf:historyOptions.asOf??Infinity}):null;
 // Separate advisory association journal. Candidate observations are supplied
 // by an external candidate generator; never feed them into the score path.
 if(!Array.isArray(reidRequests)||reidRequests.length>128)throw Error('invalid reid requests');
 const reidentification=reidRequests.map(q=>associateIdentity({...q,context:racketContext,crossCameraValidated:false}));
 const neuralResult=neuralMHT?runNeuralMHT(neuralMHT.frames,{...neuralMHT.options,context:racketContext,reidRequests}):null;
 return {diagnostics,...(neuralMHT?{neuralMHT:neuralResult}:{}),...(reidRequests.length?{reidentification}:{}),...(globalRally?{globalRally:global}:{}),...(eventHistory||globalRally?{eventHistory:history}:{}),...(feedback?.retrospective?{retrospective:feedback.retrospective}:{}),...(fixedLagResearch?{fixedLag}:{}),...(monoGlassResearch?{monoGlass}:{}),...(feedback?{feedback:{diagnostics:feedback.diagnostics,journal:feedback.journal}}:{}),trajectory,contactGuidedTrajectory,contactModelSeeds:seeded.size,contacts,glassStatus:glass.status,input:rows.map(f=>({t:f.t,readyAt:f.readyAt,strong:f.rayEvidence.filter(r=>r.provenance==='input_ray').length,weak:f.rayEvidence.filter(r=>r.provenance==='temporal_pixel_supported').length})),confirmed:false,scoreEligible:false};
}
module.exports={runMultimodal};
