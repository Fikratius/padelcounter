'use strict';
const assert=require('node:assert/strict'),{plan,ellipse}=require('../../engine/vision/active-search'),{cameraModel,runFeedbackPixels}=require('../../engine/vision/feedback-pixels'),{detect}=require('../../engine/vision/temporal-pixel'),o=require('../../engine/vision/observability'),profile=require('./original-profile.json'),{synth,grade}=require('./impact_feedback_ab');
const check=(x,msg)=>assert(x,msg);
function unitTests({plan,ellipse,cameraModel,detect,o,profile,check}){
 const cams=o.cameras.map(c=>cameraModel({id:c.id,s:c.side,position:c.o,forward:c.f,right:c.r},profile));
 const cov=(x,y,z)=>[[x,0,0],[0,y,0],[0,0,z]],C=cov(.000004,.000004,.000004);
 const c=cams.find(c=>c.id==='1:0'),e1=ellipse(c,[5,14,.9],C),e2=ellipse(c,[5,14,.9],cov(.01,.01,.01));check(e2.sigma>e1.sigma,'covariance expands search');
 const times=Array.from({length:15},(_,i)=>i/120),p=t=>[5,8.5+24*t,1.05],xyz=times.map(p),path={points:xyz,start:xyz[0],end:xyz.at(-1),startCov:C,endCov:C,weight:1,mode:'flight'};
 const report=[];
 for(const cam of cams){
  const coords=xyz.map(x=>cam.projectXYZ(x)),use=coords.filter((q,i)=>q&&Math.sign(xyz[i][1]-10)===cam.side&&q[0]>=4&&q[0]<profile.width-4&&q[1]>=4&&q[1]<profile.height-4);
  if(!use.length)continue;
  const roi=[Math.max(0,Math.floor(Math.min(...use.map(x=>x[0]))-10)),Math.max(0,Math.floor(Math.min(...use.map(x=>x[1]))-10))],width=Math.min(profile.width-roi[0],Math.ceil(Math.max(...use.map(x=>x[0]))-roi[0]+12)),height=Math.min(profile.height-roi[1],Math.ceil(Math.max(...use.map(x=>x[1]))-roi[1]+12));
  function frames(signal){return times.map((t,i)=>{const pixels=new Float64Array(width*height),xy=coords[i];if(signal&&xy&&Math.sign(xyz[i][1]-10)===cam.side)for(let k=0;k<pixels.length;k++){const x=k%width+roi[0],y=Math.floor(k/width)+roi[1];pixels[k]=20*Math.exp(-((x-xy[0])**2+(y-xy[1])**2)/1.4);}return {t,width,height,pixels};});}
  const batch={roi,frames:frames(true)},ap=plan(cam,profile,[path],[],batch,{budget:80});
  if(!ap.proposals.length)continue;
  check(ap.proposals.length<=80&&ap.partial&&ap.handoff,'bounded partial handoff');
  check(ap.frames.every(f=>Math.sign(p(f.t)[1]-10)===cam.side),'correct half');
  const hit=detect(ap.frames,ap.proposals,{noise:1,threshold:6,margin:.8});
  const empty=frames(false).filter(f=>ap.frames.some(q=>q.t===f.t)),negative=detect(empty,ap.proposals,{noise:1,threshold:6,margin:.8});
  check(!negative,'no pixel evidence no ray');
  report.push({id:cam.id,side:cam.side,frames:ap.frames.length,proposals:ap.proposals.length,hit:!!hit,negative:!!negative,first:ap.frames[0].t,last:ap.frames.at(-1).t});
 }
 check(report.some(r=>r.side===-1&&r.hit)&&report.some(r=>r.side===1&&r.hit),'both pairs detect partial visible signal '+JSON.stringify(report));
 check(plan(c,{...profile,width:640},[path],[],{frames:[],roi:[0,0]}).reason==='geometry_mismatch','reject alternate geometry');
 return report;
}
function compare({synth,grade,runFeedbackPixels,check}){
 const cases=[];
 for(const [kind,seed,visible] of [['flight',71,true],['floor',931,true],['glass',71,true],['flight',2026,false]]){
  const x=synth({kind,seed,fps:120,visible,diameter:3,contrast:12});
  const baseline=runFeedbackPixels({...x,impactFeedback:true,jointFeedback:true}),tracking=runFeedbackPixels({...x,impactFeedback:true,jointFeedback:true,immOptions:{observability:true,depthMixture:true}}),active=runFeedbackPixels({...x,impactFeedback:true,jointFeedback:true,activeSearch:true});
  const end=x.pixelBatches[0].frames.at(-1).t,pre=runFeedbackPixels({...x,impactFeedback:true,jointFeedback:true,activeSearch:true,frames:x.frames.filter(f=>f.t<=end),pixelBatches:x.pixelBatches.filter(b=>b.frames.at(-1).t<=end)});
  check(JSON.stringify(pre.rows)===JSON.stringify(active.rows.filter(f=>f.t<=end)),'causal prefix');
  check(active.rows.every(f=>f.rayEvidence.every(r=>r.provenance==='input_ray'||r.pixelResponse>=2&&r.readyAt>=f.t&&!r.confirmed)),'pixel provenance');
  cases.push({kind,seed,visible,baseline:grade(x,baseline),trackingOnly:grade(x,tracking),active:grade(x,active),baselineRays:baseline.diagnostics.weakRays,trackingOnlyRays:tracking.diagnostics.weakRays,activeRays:active.diagnostics.weakRays,diagnostics:active.diagnostics});
 }
 return cases;
}
function farControl({plan,detect,cameraModel,o,profile,check}){
 const c=o.cameras.find(x=>x.id==='1:0'),cam=cameraModel({id:c.id,s:c.side,position:c.o,forward:c.f,right:c.r},profile),times=Array.from({length:7},(_,i)=>i/120);
 const xyz=times.map(t=>[5+2*t,19,.76+t]),C=[[.0004,0,0],[0,.0004,0],[0,0,.0004]],path={points:xyz,start:xyz[0],end:xyz.at(-1),startCov:C,endCov:C,weight:1};
 const xy=xyz.map(x=>cam.projectXYZ(x)),roi=[Math.floor(xy[0][0])-18,Math.floor(xy[0][1])-18],width=40,height=40;
 const frames=times.map((t,i)=>{const pixels=new Float64Array(width*height);for(let k=0;k<pixels.length;k++){const x=k%width+roi[0],y=Math.floor(k/width)+roi[1];pixels[k]=9*Math.exp(-((x-xy[i][0])**2+(y-xy[i][1])**2)/2.5);}return {t,width,height,pixels};});
 const ap=plan(cam,profile,[path],[],{roi,frames}),hit=detect(ap.frames,ap.proposals,{noise:1,threshold:6,margin:.8});
 check(ap.subFour&&ap.proposals.length>0&&hit,'sub-four-pixel path must be searchable with positive residuals');
 const empty=frames.map(f=>({...f,pixels:new Float64Array(f.pixels.length)}));
 check(!detect(empty,ap.proposals,{noise:1,threshold:6,margin:.8}),'far empty frames must abstain');
 return {distance:9,frames:frames.length,proposals:ap.proposals.length,subFour:ap.subFour,hit:!!hit,score:hit.score};
}
const controls=unitTests({plan,ellipse,cameraModel,detect,o,profile,check}),far=farControl({plan,detect,cameraModel,o,profile,check}),cases=compare({synth,grade,runFeedbackPixels,check});console.log('ACTIVE_SEARCH '+JSON.stringify({controls,far,cases}));
