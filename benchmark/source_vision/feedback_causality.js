'use strict';
const {synth,grade}=require('./feedback_pixels_ab');
const {runFeedbackPixels}=require('../../engine/vision/feedback-pixels');
const {runMultimodal}=require('../../engine/integration/multimodal');
const {createIMMFlightTracker}=require('../../engine/vision/imm-flight');
function check(x,message){if(!x)throw Error(message);}
function run(){
 const x=synth({fps:120,diameter:3,contrast:16,seed:931}),full=runFeedbackPixels(x),fused=runMultimodal(x);
 const end=x.pixelBatches[0].frames.at(-1).t;
 const prefix=runFeedbackPixels({...x,frames:x.frames.filter(f=>f.t<=end),pixelBatches:x.pixelBatches.filter(b=>b.frames.at(-1).t<=end)});
 check(JSON.stringify(prefix.rows)===JSON.stringify(full.rows.filter(f=>f.t<=end)),'future data altered earlier completed batch');
 check(full.diagnostics.immPrior>0,'spatial feedback unused');
 check(fused.diagnostics.weakRays===full.diagnostics.weakRays,'pipeline lost recovered rays');
 check(!fused.scoreEligible&&!fused.confirmed&&fused.contacts.every(e=>!e.scoreEligible&&!e.confirmed)&&fused.trajectory.every(e=>!e.confirmed&&(!e.weakPixelInput||!e.observed)),'unsafe output');
 const plain=createIMMFlightTracker({temporal:true}),forecast=createIMMFlightTracker({temporal:true});let forecastCount=0;
 for(let i=0;i<x.frames.length;i++){
  const a=plain.step(x.frames[i]),b=forecast.step(x.frames[i]);
  check(JSON.stringify(a)===JSON.stringify(b),'forecast changed tracker state');
  const h=forecast.forecastWindow(x.frames[i].t+.01,x.frames[i].t+.05);forecastCount+=h.length;
 }
 check(forecastCount>0,'forecast test vacuous');
 const floor=[];
 for(const fps of [60,120])for(const seed of [71,931]){
  const input=synth({fps,seed,kind:'floor',diameter:3,contrast:16}),out=runFeedbackPixels(input);
  floor.push({fps,seed,immPrior:out.diagnostics.immPrior,...grade(input,out)});
 }
 return {checks:{causalPrefix:true,forecastReadOnly:true,fusedRayCount:fused.diagnostics.weakRays,forecastCount,noScoring:true},floor,limitations:['Synthetic primary rays and fixed image tiles; floor trajectory uses same nominal camera geometry, not a measured match.','No independent real video or scoring labels; test confirms software behavior only.']};
}
if(require.main===module)console.log(JSON.stringify(run(),null,2));
module.exports={run};
