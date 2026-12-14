'use strict';
// Delayed, research-only fusion. Temporal pixels are model-selected weak
// optical evidence, not independent confirmed observations. No scoring output.
const {detect,response,kernel}=require('../vision/temporal-pixel');
const {createIMMFlightTracker}=require('../vision/imm-flight');
const {scanGlassRays}=require('../vision/glass-ray-fit');
const {audioFeatures,associateAudio}=require('../vision/impact-audio');
const {valid}=require('../vision/ray-flight');
const norm=a=>Math.hypot(...a),dist=(a,b)=>norm(a.map((x,i)=>x-b[i]));
const vec=v=>Array.isArray(v)?v:[v.x,v.y,v.z];
function runMultimodal({frames=[],cameras=[],pixelWindows=[],calibration=null,audio=null,immOptions={},glassOptions={}}={}){
 if(!Array.isArray(frames)||frames.some((f,i)=>!Number.isFinite(f.t)||(i&&f.t<=frames[i-1].t)||(f.rayEvidence??[]).some(r=>!valid(r))))throw Error('invalid multimodal timeline');
 const index=new Map(frames.map((f,i)=>[f.t,i])),by=new Map(cameras.map(c=>[c.id,c]));
 if(by.size!==cameras.length)throw Error('duplicate camera calibration');
 const rows=frames.map(f=>({t:f.t,readyAt:f.t,rayEvidence:(f.rayEvidence??[]).map(r=>({...r,origin:r.origin.slice(),direction:r.direction.slice(),provenance:'input_ray',readyAt:f.t}))}));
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
 const imm=createIMMFlightTracker({...immOptions,temporal:true});let ready=-Infinity;
 const trajectory=rows.map(f=>{
  ready=Math.max(ready,f.readyAt);
  const o=imm.step(f),weak=f.rayEvidence.some(r=>r.provenance==='temporal_pixel_supported');
  return {...o,readyAt:ready,inputRayCount:f.rayEvidence.length,weakPixelInput:weak,observed:weak?false:o.observed??false,stereoObserved:weak?false:o.stereoObserved??false,confirmed:false,identityCertified:false};
 });
 const glass=scanGlassRays(rows,glassOptions);
 // Time alignment is supplied by caller, never inferred from collision truth.
 const events=Array.isArray(audio?.events)?audio.events.map(e=>({...e,features:e.pcm?audioFeatures(e.pcm,e.hz):e.features??null})).filter(e=>e.observed===true&&Number.isFinite(e.t)&&Number.isFinite(e.readyAt)&&e.readyAt>=e.t&&e.readyAt<=audio.availableThrough):[];
 const contacts=glass.events.map(e=>{
  const span=glassOptions.arcSpan??.20;
  const support=rows.filter(f=>f.t>=e.t-(glassOptions.maxGap??.24)-span&&f.t<=e.readyAt);
  const opticalReady=Math.max(e.readyAt,...support.map(f=>f.readyAt)),weak=support.flatMap(f=>f.rayEvidence).filter(r=>r.provenance==='temporal_pixel_supported').length;
  // IMM uses the same rays: agreement is diagnostic, not independent evidence.
  const relevant=trajectory.filter(q=>q.readyAt<=opticalReady&&q.eventHypothesis&&Math.abs(q.eventHypothesis.t-e.t)<=.06&&dist(q.eventHypothesis.xyz,e.xyz)<=.35);
  const immStatus=relevant.some(q=>q.eventHypothesis.kind==='glass')?'consistent':relevant.some(q=>q.eventHypothesis.kind!=='glass')?'competing':'unavailable';
  const timeSigma=Math.max(.005,(e.timeInterval[1]-e.timeInterval[0])/2);
  const sound=audio?.clockCertified===true&&Number.isFinite(audio.availableThrough)?associateAudio({...e,timeSigma},events,audio):null;
  // Require the whole coincidence window to have elapsed before declaring
  // a unique acoustic match. A match never establishes the material class.
  const acoustic=sound&&audio.availableThrough>=sound.expectedArrival+sound.window?sound:null;
  const matching=acoustic?events.filter(q=>q.t===acoustic.arrival):[];
  const readyAt=acoustic?Math.max(opticalReady,acoustic.expectedArrival+acoustic.window,...matching.map(q=>q.readyAt)):opticalReady;
  return {...e,readyAt,weakPixelRaysInContext:weak,immStatus,acoustic,classification:acoustic?'geometry_and_acoustic_coincidence':'geometry_only',confirmed:false,identityCertified:false,scoreEligible:false};
 });
 return {diagnostics,trajectory,contacts,glassStatus:glass.status,input:rows.map(f=>({t:f.t,readyAt:f.readyAt,strong:f.rayEvidence.filter(r=>r.provenance==='input_ray').length,weak:f.rayEvidence.filter(r=>r.provenance==='temporal_pixel_supported').length})),confirmed:false,scoreEligible:false};
}
module.exports={runMultimodal};
