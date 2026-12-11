'use strict';
const {standAPI,samples,geom,classify,cameras,sinAngle}=require('./sweep');
const {triangulate}=require('../../engine/vision/tracker');
const rad=Math.PI/180;
function lensFor(m,hfov){const f=m.w/(2*Math.tan(hfov*rad/2));return {width:m.w,imageHeight:m.h,hfov,vfov:2*Math.atan(m.h/(2*f))/rad,tanH:m.w/(2*f),tanV:m.h/(2*f),fx:f,fy:f};}
function geometry(api,s,m,g,hfov){
 const l=lensFor(m,hfov),cs={1:cameras(g,1),'-1':cameras(g,-1)};
 let usable=0,mono=0,far=0,farN=0,end=0,endN=0,near=0,nearN=0;
 for(const r of s.rows){
  const [c,d]=cs[r.p.x>=0?1:-1],a=geom(api,c,r),b=geom(api,d,r),x=classify(a,l),y=classify(b,l),angle=x.qualified&&y.qualified?sinAngle(a,b):0;
  const good=angle>=.015&&Math.hypot(a.range,b.range)*.5/l.fx/angle<=.25;
  usable+=+good;mono+=+(x.qualified||y.qualified);
  if(r.far){farN++;far+=+good;}if(r.net){nearN++;near+=+good;}if(r.terminal){endN++;end+=+good;}
 }
 return {id:m.id,...g,hfov,vfov:l.vfov,fps:s.fps,total:s.rows.length,usablePct:100*usable/s.rows.length,monoPct:100*mono/s.rows.length,farPct:100*far/farN,nearPct:100*near/nearN,endPct:100*end/endN};
}
function noisy(api,s,m,g,hfov,amp){
 const l=lensFor(m,hfov),cs={1:cameras(g,1),'-1':cameras(g,-1)};
 let accepted=0,correct=0,far=0,farN=0,end=0,endN=0;const errs=[];
 const vec=p=>[p.x,p.y,p.z];
 function jitter(i,j,k){let x=Math.imul(i+1,0x9e3779b1)^Math.imul(j+1,0x85ebca6b)^Math.imul(k+1,0xc2b2ae35);x=Math.imul(x^(x>>>16),0x7feb352d);x=Math.imul(x^(x>>>15),0x846ca68b);return amp*(2*((x^(x>>>16))>>>0)/4294967296-1);}
 for(let i=0;i<s.rows.length;i++){
  const r=s.rows[i],side=r.p.x>=0?1:-1;
  if(r.far)farN++;if(r.terminal)endN++;
  const rays=cs[side].flatMap((c,j)=>{
   const a=geom(api,c,r);if(!classify(a,l).qualified)return [];
   const quant=x=>Math.round(x*8)/8,u=quant(l.width/2+l.fx*a.h/a.d+jitter(i,j,0)),v=quant(l.imageHeight/2-l.fy*a.z/a.d+jitter(i,j,1));
   if(u<0||u>l.width||v<0||v>l.imageHeight)return [];
   const h=(u-l.width/2)/l.fx,z=(l.imageHeight/2-v)/l.fy;
   return [{camera:String(j),origin:vec(c.position),direction:[c.forward.x+h*c.right.x,c.forward.y+h*c.right.y,z],angularSigma:Math.max(.5,amp/Math.sqrt(3))/l.fx}];
  });
  const q=triangulate(rays);
  if(!q||Math.sign(q.position[0])!==side)continue;
  const e=Math.hypot(q.position[0]-r.p.x,q.position[1]-r.p.y,q.position[2]-r.p.z);
  accepted++;errs.push(e);if(e<=.25){correct++;far+=+r.far;end+=+r.terminal;}
 }
 errs.sort((a,b)=>a-b);
 return {noiseBoundPx:amp,acceptedPct:100*accepted/s.rows.length,correct25Pct:100*correct/s.rows.length,farCorrect25Pct:100*far/farN,endCorrect25Pct:100*end/endN,p95m:errs.length?errs[Math.floor((errs.length-1)*.95)]:null};
}
function run(runtime,catalog){
 const api=standAPI(runtime),s=samples(api,42,20),rows=[],validation=[];
 for(const m of catalog){
  const found=[];
  for(const baseline of [.12,.2,.3,.4])for(const yaw of [0,14,25])for(const hfov of [90,110,130])found.push(geometry(api,s,m,{baseline,mountHeight:.76,yaw},hfov));
  rows.push(...found);
  const v=samples(api,137,Math.min(120,m.fps)),rank=(a,b)=>b.usablePct-a.usablePct||b.endPct-a.endPct;
  for(const baseline of [.12,.2,.3,.4]){
   const best=found.filter(r=>r.baseline===baseline).sort(rank)[0],g={baseline,mountHeight:.76,yaw:best.yaw};
   validation.push({...geometry(api,v,m,g,best.hfov),model:m.name,points:v.points,rawMono8MBps:4*m.w*m.h*v.fps/1e6,noise:[.5,1.5].map(a=>noisy(api,v,m,g,best.hfov,a))});
  }
 }
 return {search:{seed:42,fps:20,rows},validation,limitations:['Actual manufacturer resolution and nominal full-frame rate (validation capped at 120 fps), but not physical camera measurements.','Square-pixel ideal rectilinear optics; VFOV derived from aspect ratio. 90/110/130 H are hypothetical lens options, availability and lens image circle not verified. Stock B0224 110H/90V is NOT reproduced in this square-pixel model.','Same synthetic game generator; one held seed; no images, SNR, MTF, Bayer, distortion, heat, trigger jitter, or compression modeled.','Noise is injected in 2D coordinates, not image noise. True center is known at sensor simulation boundary; no detector false positives.','No MHT or scoring in this camera sweep. 25 cm localization is not score accuracy.','Raw bandwidth is four-camera Mono8 equivalent; actual output may differ. No physical enclosure fit certification.']};
}
module.exports={run,geometry,noisy,lensFor};
if(require.main===module){
 const fs=require('node:fs'),path=require('node:path');
 const result=run(fs.readFileSync(path.resolve(__dirname,'../../src/blocks/01-runtime.js'),'utf8'),JSON.parse(fs.readFileSync(path.join(__dirname,'camera-catalog.json'),'utf8')));
 fs.writeFileSync(process.argv[2]??'camera-model-results.json',JSON.stringify(result,null,2)+'\n');
 console.log('CAMERA_LAB '+JSON.stringify(result.validation.map(x=>({id:x.id,baseline:x.baseline,fps:x.fps,usable:x.usablePct,noise:x.noise}))));
}
