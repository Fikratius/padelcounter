'use strict';
const {synth,grade}=require('./impact_feedback_ab');
const {cameraModel,runFeedbackPixels}=require('../../engine/vision/feedback-pixels');
const profile=require('./original-profile.json');
function run(){
 const rows=[];
 for(const kind of ['floor','glass','flight'])for(const fps of [60,120])for(const seed of [71,931,2026]){
  const x=synth({kind,fps,seed,diameter:3,contrast:16}),cams=x.cameras.filter(c=>c.s===1).map(c=>cameraModel(c,profile)),by=new Map(cams.map(c=>[c.id,c]));
  const inside=q=>q&&q[0]>=0&&q[0]<profile.width&&q[1]>=0&&q[1]<profile.height;
  let before=0,after=0,one=0,both=0,neither=0;
  const frames=x.frames.map(f=>{before+=f.rayEvidence.length;const rayEvidence=f.rayEvidence.filter(r=>inside(by.get(r.camera).projectDirection(r.direction)));after+=rayEvidence.length;return {...f,rayEvidence};});
  for(const [t,p] of x.truth){if(t<x.warmTime)continue;const n=cams.filter(c=>inside(c.projectXYZ(p))).length;one+=+(n===1);both+=+(n===2);neither+=+(n===0);}
  const input={...x,frames},b=runFeedbackPixels({...input,impactFeedback:true}),o=runFeedbackPixels({...input,impactFeedback:true,jointFeedback:true});
  rows.push({kind,fps,seed,initialRaysBefore:before,initialRaysAfter:after,one,both,neither,base:grade(input,b),joint:grade(input,o),paired:o.diagnostics.jointPaired});
 }
 const summary=Object.fromEntries(['floor','glass','flight'].map(k=>{const r=rows.filter(x=>x.kind===k),sum=f=>r.reduce((s,x)=>s+f(x),0);return [k,{cases:r.length,removedInitialRays:sum(x=>x.initialRaysBefore-x.initialRaysAfter),one:sum(x=>x.one),both:sum(x=>x.both),neither:sum(x=>x.neither),baseCorrect:sum(x=>x.base.correct),jointCorrect:sum(x=>x.joint.correct),base3D:sum(x=>x.base.after.correct),joint3D:sum(x=>x.joint.after.correct),paired:sum(x=>x.paired)}];}));
 return {profile,summary,rows,limitations:['Original synthetic impact generator allowed primary rays outside image bounds; this audit filters those rays before both paired runs.','Coverage is projection-only, not a physical visibility or detector guarantee.','No camera geometry or scoring changes.']};
}
if(require.main===module)console.log(JSON.stringify(run(),null,2));
module.exports={run};
