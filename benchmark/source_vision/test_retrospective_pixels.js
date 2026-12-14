'use strict';
const assert=require('node:assert/strict'),{cameraModel,runFeedbackPixels}=require('../../engine/vision/feedback-pixels'),{recover}=require('../../engine/vision/retrospective-pixels'),o=require('../../engine/vision/observability'),profile=require('./original-profile.json');
function fixture({kind='floor',fps=120,gap=.20,visible=true,seed=71}={},deps){
 const {o,profile,cameraModel}=deps,cameras=o.cameras.map(c=>({id:c.id,s:c.side,position:c.o,forward:c.f,right:c.r})),models=new Map(cameras.map(c=>[c.id,cameraModel(c,profile)]));
 const pair=[...models.values()].filter(c=>c.side===1),warm=8,missing=Math.round(gap*fps),end=warm+missing,hit=(warm+end-1)/(2*fps),truth=new Map(),frames=[],pixelBatches=[];
 function rnd(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return (seed+.5)/4294967296;}
 function pos(t){const d=t-hit;if(kind==='floor')return [5+.4*d,14+2*d,.0325+(d<0?-4:3)*d-4.905*d*d];if(kind==='glass')return [5,19.9675+(d<0?8:-6)*d,1.3+.6*d-4.905*d*d];return [5+.4*d,14+2*d,1.3+.6*d-4.905*d*d];}
 for(let i=0;i<end+8;i++){const t=i/fps,p=pos(t);truth.set(t,p);const rays=i<warm||i>=end?pair.map(c=>{const xy=c.projectXYZ(p);return {...c.ray(...xy),angularSigma:.0001};}):[];frames.push({t,rayEvidence:rays});}
 for(const c of pair){
  // Fixed camera tile for entire gap, not a crop moving with truth.
  const center=c.projectXYZ(kind==='glass'?[5,19.5,1.3]:[5,14,kind==='floor'?.3:1.3]),roi=center.map((v,i)=>Math.max(0,Math.min([profile.width,profile.height][i]-128,Math.floor(v)-64))),width=128,height=128;
  for(let start=warm;start<end;start+=7){const fs=frames.slice(start,Math.min(start+7,end));if(fs.length<3)continue;
   pixelBatches.push({camera:c.id,roi,noise:2,frames:fs.map(f=>{const xy=c.projectXYZ(truth.get(f.t)),pixels=new Float64Array(width*height);for(let k=0;k<pixels.length;k++){const x=k%width+roi[0],y=Math.floor(k/width)+roi[1],n=2*Math.sqrt(-2*Math.log(rnd()))*Math.cos(2*Math.PI*rnd());pixels[k]=n+(visible?16*Math.exp(-((x-xy[0])**2+(y-xy[1])**2)/2.5):0);}return {t:f.t,width,height,pixels};})});
  }
 }
 return {frames,cameras,models,calibration:profile,pixelBatches,truth,hit,returnAt:end/fps};
}
function experiment(deps,check){
 const {recover,runFeedbackPixels}=deps,results=[];
 for(const opt of [{kind:'floor',gap:.20},{kind:'glass',gap:.20},{kind:'flight',gap:.20},{kind:'floor',gap:.35},{kind:'floor',gap:.20,visible:false}]){
  const x=fixture(opt,deps),out=recover({...x}),prefix=recover({...x,frames:x.frames.filter(f=>f.t<x.returnAt)});check(prefix.revisions.length===0&&prefix.contacts.length===0,'no early revision');
  let good=0,bad=0;for(const r of out.revisions){const c=x.models.get(r.camera),p=c.projectDirection(r.direction),q=c.projectXYZ(x.truth.get(r.t));if(Math.hypot(p[0]-q[0],p[1]-q[1])<=2)good++;else bad++;check(r.readyAt>=x.returnAt&&r.readyAt-r.t<=.5+1e-8&&!r.confirmed&&!r.scoreEligible&&r.pixelResponse>=2.5,'provenance');}
  check(new Set(out.revisions.map(r=>r.t+'/'+r.camera)).size===out.revisions.length,'no duplicate ray');
  check(out.contacts.every(c=>!c.confirmed&&!c.scoreEligible&&c.readyAt>=x.returnAt),'advisory only');if(opt.visible===false)check(!out.revisions.length&&!out.contacts.length,'empty pixels');
  if(opt.kind==='flight')check(!out.contacts.length,'no invented collision in free flight');
  if(opt.kind==='floor'&&opt.visible!==false)check(out.contacts.some(c=>c.kind==='floor'&&Math.abs(c.t-x.hit)<.03),'floor recovery regression');
  if(opt.visible!==false)check(good>0&&bad===0,'positive recovery regression');
  results.push({...opt,correct:good,wrong:bad,contacts:out.contacts.map(c=>({kind:c.kind,t:c.t,readyAt:c.readyAt,matched:c.kind===opt.kind&&Math.abs(c.t-x.hit)<.03})),windows:out.windows,stats:out.stats});
 }
 const x=fixture({kind:'floor'},deps),a=runFeedbackPixels(x),b=runFeedbackPixels({...x,retrospective:true});check(JSON.stringify(a.rows)===JSON.stringify(b.rows),'causal rows unchanged');
 const r=recover(x),t=r.windows[0].readyAt,pre=recover({...x,frames:x.frames.filter(f=>f.t<=t)});check(JSON.stringify(pre.revisions)===JSON.stringify(r.revisions),'prefix after ready unchanged');
 const late=recover({...x,frames:x.frames.map(f=>({...f,rayEvidence:f.rayEvidence.map(r=>({...r,readyAt:f.t+.1}))}))});check(!late.revisions.length,'late primary rays not anchors');
 const one=recover({...x,pixelBatches:x.pixelBatches.filter(b=>b.camera==='1:0')});check(!one.revisions.length&&!one.contacts.length,'one camera not enough');
 return results;
}
if(require.main===module){const results=experiment({o,profile,cameraModel,recover,runFeedbackPixels},(x,msg)=>assert(x,msg));console.log('RETROSPECTIVE_PIXEL '+JSON.stringify(results));}
module.exports={fixture};
