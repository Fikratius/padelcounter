'use strict';
const {runFeedbackPixels,cameraModel}=require('../../engine/vision/feedback-pixels');
const {createIMMFlightTracker}=require('../../engine/vision/imm-flight');
const profile=require('./original-profile.json');
const a=profile.yawDegrees*Math.PI/180;
const cameras=[1,-1].flatMap(s=>[-1,1].map((y,i)=>{const f=[s*Math.cos(a),y*Math.sin(a),0];return {id:(s===1?'П':'Л')+(i+1),s,position:[-s*.045,y*profile.baselineMeters/2,profile.mountHeightMeters],forward:f,right:[-f[1],f[0],0]}}));
const models=cameras.filter(c=>c.s===1).map(c=>cameraModel(c,profile));
function rng(seed){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return (seed+.5)/4294967296;};}
function synth({fps=120,diameter=3,contrast=12,seed=71,kind='flight',visible=true}={}){
 const random=rng(seed),noise=4,N=Math.round(.36*fps),warm=Math.round(.12*fps),window=fps===120?7:5,frames=[],truth=new Map(),pixelBatches=[];
 const pos=t=>{const d=t-.12;
  return [5+.35*d,12.4+3*d,kind==='floor'?.0325+(d<.07?-2:1.6)*(d-.07)-4.905*(d-.07)**2:1.25+.8*d-4.905*d*d];};
 // A fixed region of the court, not a crop centred on each true ball.
 const tiles=models.map(c=>{const p=c.projectXYZ([5,12.7,1]);return {c,roi:[Math.max(0,Math.floor(p[0]-104)),Math.max(0,Math.floor(p[1]-104))]};});
 for(let i=0;i<=N;i++){const t=i/fps,xyz=pos(t),rays=[];truth.set(t,xyz);
  if(i<warm)for(const c of models){const p=c.projectXYZ(xyz);if(!p)continue;rays.push({...c.ray(p[0]+(random()-.5)*.16,p[1]+(random()-.5)*.16),angularSigma:.0005});}
  frames.push({t,rayEvidence:rays});
 }
 for(let start=warm;start+window-1<=N;start+=window)for(const {c,roi} of tiles){
  const w=Math.min(208,profile.width-roi[0]),h=Math.min(208,profile.height-roi[1]);
  const fs=frames.slice(start,start+window).map(f=>{
   const xy=c.projectXYZ(truth.get(f.t)),pixels=new Float64Array(w*h),s=diameter/2.355;
   for(let j=0;j<pixels.length;j++){const x=j%w,y=Math.floor(j/w),n=noise*Math.sqrt(-2*Math.log(random()))*Math.cos(2*Math.PI*random());
    pixels[j]=n+(visible&&xy?contrast*Math.exp(-((x-(xy[0]-roi[0]))**2+(y-(xy[1]-roi[1]))**2)/(2*s*s)):0);}
   return {t:f.t,width:w,height:h,pixels};
  });
  pixelBatches.push({camera:c.id,roi,frames:fs,noise});
 }
 return {frames,cameras,calibration:profile,pixelBatches,truth,warmTime:warm/fps};
}
function grade(input,o){
 let correct=0,wrong=0;
 for(const f of o.rows)for(const r of f.rayEvidence.filter(r=>r.provenance==='temporal_pixel_supported')){
  const c=models.find(c=>c.id===r.camera),xy=c.projectDirection(r.direction),expected=c.projectXYZ(input.truth.get(f.t));
  if(Math.hypot(...xy.map((x,j)=>x-expected[j]))<=2)correct++;else wrong++;
  if(r.readyAt<f.t||r.confirmed)throw Error('weak ray provenance violated');
 }
 const track=fs=>{const tr=createIMMFlightTracker({temporal:true});return fs.map(f=>tr.step(f));};
 const before=track(input.frames),after=track(o.rows),gradeTrack=rs=>{let available=0,correct=0,wrong=0;for(const r of rs){if(r.t<input.warmTime||!r.xyz)continue;available++;if(Math.hypot(...r.xyz.map((x,j)=>x-input.truth.get(r.t)[j]))<=.25)correct++;else wrong++;}return {available,correct,wrong};};
 return {correct,wrong,before:gradeTrack(before),after:gradeTrack(after)};
}
function run(){
 const cases=[];
 for(const fps of [60,120])for(const diameter of [2,3])for(const contrast of [8,16])for(const seed of [71,931]){
  const input=synth({fps,diameter,contrast,seed}),o=runFeedbackPixels(input);
  const imageOnly=runFeedbackPixels({...input,immFeedback:false});
  cases.push({fps,diameter,contrast,seed,...o.diagnostics,...grade(input,o),imageOnly:grade(input,imageOnly)});
 }
 const controls=[];
 for(const fps of [60,120])for(const seed of [71,931]){
  const input=synth({fps,seed,visible:false}),o=runFeedbackPixels(input),cold=runFeedbackPixels({...input,frames:input.frames.map(f=>({...f,rayEvidence:[]}))});
  controls.push({fps,seed,falseRays:o.diagnostics.weakRays,coldRays:cold.diagnostics.weakRays});
 }
 const sum=(k)=>cases.reduce((a,b)=>a+b[k],0);
 const total={cases:cases.length,weakRays:sum('weakRays'),correct:sum('correct'),wrong:sum('wrong'),immPrior:sum('immPrior'),imagePrior:sum('imagePrior'),noPrior:sum('noPrior'),before:cases.reduce((a,b)=>a+b.before.correct,0),after:cases.reduce((a,b)=>a+b.after.correct,0),imageOnlyCorrect:cases.reduce((a,b)=>a+b.imageOnly.correct,0),imageOnlyWrong:cases.reduce((a,b)=>a+b.imageOnly.wrong,0),imageOnlyTrajectory:cases.reduce((a,b)=>a+b.imageOnly.after.correct,0),falseRays:controls.reduce((a,b)=>a+b.falseRays,0),coldRays:controls.reduce((a,b)=>a+b.coldRays,0)};
 return {profile,total,cases,controls,limitations:['Synthetic noisy Gaussian spots in fixed camera tiles, no actual B0224 imagery.','Initial primary optical rays generated with small noise; no oracle motion proposals or target-centred crops after initialization.','Same controlled flight across seeds and parameters, not independent match scenarios.','No automatic scoring or verified contacts.']};
}
if(require.main===module)console.log(JSON.stringify(run(),null,2));
module.exports={run,synth,grade};
