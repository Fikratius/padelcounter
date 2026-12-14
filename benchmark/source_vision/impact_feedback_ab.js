'use strict';
const {runFeedbackPixels,cameraModel}=require('../../engine/vision/feedback-pixels');
const {createIMMFlightTracker}=require('../../engine/vision/imm-flight');
const profile=require('./original-profile.json');
const a=profile.yawDegrees*Math.PI/180;
const cameras=[1,-1].flatMap(s=>[-1,1].map((y,i)=>{const f=[s*Math.cos(a),y*Math.sin(a),0];return {id:(s===1?'П':'Л')+(i+1),s,position:[-s*.045,y*profile.baselineMeters/2,profile.mountHeightMeters],forward:f,right:[-f[1],f[0],0]}}));
const models=cameras.filter(c=>c.s===1).map(c=>cameraModel(c,profile));
function rng(seed){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return (seed+.5)/4294967296;};}
function synth({fps=120,diameter=3,contrast=12,seed=71,kind='flight',visible=true,impactTime=.155}={}){
 const random=rng(seed),noise=4,N=Math.round(.36*fps),warm=Math.round(.12*fps),window=fps===120?7:5,frames=[],truth=new Map(),pixelBatches=[];
 const pos=t=>{const d=t-impactTime;
  if(kind==='floor')return [5+.35*d,12.4+3*d,.0325+(d<0?-3:2.1)*d-4.905*d*d];
  if(kind==='glass')return [9.9675+(d<0?5:-3.5)*d,17+.7*d,1.3+.5*d-4.905*d*d];
  return [5+.35*d,12.4+3*d,1.25+.8*d-4.905*d*d];};
 // A fixed region of the court, not a crop centred on each true ball.
 const tiles=models.map(c=>{const p=c.projectXYZ(kind==='floor'?[5,12.4,.15]:kind==='glass'?[9.6,17,1.3]:[5,12.7,1]);return {c,roi:[Math.max(0,Math.floor(p[0]-128)),Math.max(0,Math.floor(p[1]-128))]};});
 for(let i=0;i<=N;i++){const t=i/fps,xyz=pos(t),rays=[];truth.set(t,xyz);
  if(i<warm)for(const c of models){const p=c.projectXYZ(xyz);if(!p)continue;rays.push({...c.ray(p[0]+(random()-.5)*.16,p[1]+(random()-.5)*.16),angularSigma:.0005});}
  frames.push({t,rayEvidence:rays});
 }
 for(let start=warm;start+window-1<=N;start+=window)for(const {c,roi} of tiles){
  const w=Math.min(256,profile.width-roi[0]),h=Math.min(256,profile.height-roi[1]);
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
 const rows=[],controls=[];
 for(const kind of ['floor','glass','flight'])for(const fps of [60,120])for(const seed of [71,931,2026]){
  const x=synth({fps,seed,kind,diameter:3,contrast:16}),b=runFeedbackPixels(x),o=runFeedbackPixels({...x,impactFeedback:true});
  const end=x.pixelBatches[0].frames.at(-1).t,prefix=runFeedbackPixels({...x,impactFeedback:true,frames:x.frames.filter(f=>f.t<=end),pixelBatches:x.pixelBatches.filter(b=>b.frames.at(-1).t<=end)});
  if(JSON.stringify(prefix.rows)!==JSON.stringify(o.rows.filter(f=>f.t<=end)))throw Error('future frame leakage');
  rows.push({kind,fps,seed,base:grade(x,b),next:grade(x,o),impactPrior:o.diagnostics.impactPrior,impactAccepted:o.diagnostics.impactAccepted,modes:o.journal.map(y=>y.selectedMode)});
 }
 for(const kind of ['floor','glass'])for(const fps of [60,120])for(const seed of [71,931]){
  const x=synth({fps,seed,kind,visible:false}),o=runFeedbackPixels({...x,impactFeedback:true});
  controls.push({kind,fps,seed,falseRays:o.diagnostics.weakRays,impactAccepted:o.diagnostics.impactAccepted});
 }
 const summary=Object.fromEntries(['floor','glass','flight'].map(k=>{const r=rows.filter(x=>x.kind===k);return [k,{cases:r.length,baseCorrect:r.reduce((s,x)=>s+x.base.correct,0),nextCorrect:r.reduce((s,x)=>s+x.next.correct,0),baseWrong:r.reduce((s,x)=>s+x.base.wrong,0),nextWrong:r.reduce((s,x)=>s+x.next.wrong,0),base3D:r.reduce((s,x)=>s+x.base.after.correct,0),next3D:r.reduce((s,x)=>s+x.next.after.correct,0),base3DWrong:r.reduce((s,x)=>s+x.base.after.wrong,0),next3DWrong:r.reduce((s,x)=>s+x.next.after.wrong,0),impactAccepted:r.reduce((s,x)=>s+x.impactAccepted,0)}]}));
 return {profile,summary,rows,controls,causalPrefix:true,limitations:['Synthetic primary rays and Gaussian spots in fixed court tiles. Floor tile corrected relative to older benchmark; paired baseline and new method use exactly same input.','No true B0224 imagery, no certified contacts or scoring.','One fixed impact time and restitution per geometry, three noise seeds.','Racket mode not tested: requires independent observed racket context and impulse hypotheses.']};
}
if(require.main===module)console.log(JSON.stringify(run(),null,2));
module.exports={run,synth,grade};
