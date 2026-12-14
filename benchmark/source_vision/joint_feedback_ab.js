'use strict';
const {synth,grade}=require('./impact_feedback_ab');
const {runFeedbackPixels,cameraModel}=require('../../engine/vision/feedback-pixels');
const {alternatives,detect}=require('../../engine/vision/temporal-pixel');
const {associate}=require('../../engine/vision/pixel-pair-association');
const profile=require('./original-profile.json');
function addSpot(f,x,y,amp){
 for(let j=Math.max(0,Math.floor(y)-5);j<=Math.min(f.height-1,Math.ceil(y)+5);j++)
 for(let i=Math.max(0,Math.floor(x)-5);i<=Math.min(f.width-1,Math.ceil(x)+5);i++)
  f.pixels[j*f.width+i]+=amp*Math.exp(-((i-x)**2+(j-y)**2)/(2*1.1**2));
}
function fixture(seed,kind,shift,amp){
 const x=synth({fps:120,seed,kind,diameter:3,contrast:13});
 // Distractor is a second moving light spot in one camera, offset in
 // the image vertically. No truth is passed to the actual detector.
 const cam=x.cameras.find(c=>c.id==='П1'),m=cameraModel(cam,profile);
 for(const b of x.pixelBatches.filter(b=>b.camera===cam.id))for(const f of b.frames){
  const p=m.projectXYZ(x.truth.get(f.t));addSpot(f,p[0]-b.roi[0],p[1]-b.roi[1]+shift,amp);
 }
 return x;
}
function run(){
 const rows=[];
 for(const kind of ['floor','glass','flight'])for(const fps of [60,120])for(const seed of [71,931,2026]){
  const x=synth({kind,fps,seed,diameter:3,contrast:16}),b=runFeedbackPixels({...x,impactFeedback:true}),o=runFeedbackPixels({...x,impactFeedback:true,jointFeedback:true});
  rows.push({kind,fps,seed,base:grade(x,b),next:grade(x,o),diag:o.diagnostics});
 }
 const clutter=[];
 for(const kind of ['floor','glass','flight'])for(const seed of [71,931,2026])for(const shift of [3,5]){
  const x=fixture(seed,kind,shift,16),b=runFeedbackPixels({...x,impactFeedback:true}),o=runFeedbackPixels({...x,impactFeedback:true,jointFeedback:true});
  const end=x.pixelBatches[0].frames.at(-1).t,prefix=runFeedbackPixels({...x,impactFeedback:true,jointFeedback:true,frames:x.frames.filter(f=>f.t<=end),pixelBatches:x.pixelBatches.filter(b=>b.frames.at(-1).t<=end)});
  if(JSON.stringify(prefix.rows)!==JSON.stringify(o.rows.filter(f=>f.t<=end)))throw Error('causal prefix mismatch');
  clutter.push({kind,seed,shift,base:grade(x,b),next:grade(x,o),diag:o.diagnostics});
 }
 const controls=[];
 for(const kind of ['floor','glass'])for(const seed of [71,931,2026]){
  const x=synth({kind,seed,visible:false}),o=runFeedbackPixels({...x,impactFeedback:true,jointFeedback:true});
  controls.push({kind,seed,falseRays:o.diagnostics.weakRays});
 }
 function summary(rs){return Object.fromEntries(['floor','glass','flight'].map(k=>{const r=rs.filter(x=>x.kind===k),sum=f=>r.reduce((s,x)=>s+f(x),0);return [k,{cases:r.length,baseCorrect:sum(x=>x.base.correct),nextCorrect:sum(x=>x.next.correct),baseWrong:sum(x=>x.base.wrong),nextWrong:sum(x=>x.next.wrong),base3D:sum(x=>x.base.after.correct),next3D:sum(x=>x.next.after.correct),base3DWrong:sum(x=>x.base.after.wrong),next3DWrong:sum(x=>x.next.after.wrong),paired:sum(x=>x.diag.jointPaired),rescued:sum(x=>x.diag.jointRescued),ambiguous:sum(x=>x.diag.jointAmbiguous),incompatible:sum(x=>x.diag.jointIncompatible)}]}));}
 return {profile,clean:summary(rows),clutter:summary(clutter),rows,clutterRows:clutter,controls,causalPrefix:true,limitations:['Synthetic primary rays and Gaussian spots only; added single-camera vertical distractor, not representative of all real clutter.','No physical B0224 imagery or score verification.','Only bounded pair association per batch; not persistent multi-camera MHT across multiple batches.','Geometry feasibility does not certify identity or depth; no points awarded.']};
}
if(require.main===module)console.log(JSON.stringify(run(),null,2));
module.exports={run,fixture};
