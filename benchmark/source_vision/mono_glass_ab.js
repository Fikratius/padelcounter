'use strict';
const {fitMonoGlass,scanMonoGlass}=require('../../engine/vision/mono-glass-fit');
const {fitGlassRays}=require('../../engine/vision/glass-ray-fit');
const profile=require('./original-profile.json');
const a=profile.yawDegrees*Math.PI/180,fx=profile.width/(2*Math.tan(profile.hfov*Math.PI/360)),fy=profile.height/(2*Math.tan(profile.vfov*Math.PI/360));
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=a=>Math.hypot(...a);
const cams=[1,-1].flatMap(side=>[-1,1].map((y,i)=>{const f=[side*Math.cos(a),y*Math.sin(a),0];return {camera:(side===1?'П':'Л')+(i+1),side,origin:[-side*.045,y*profile.baselineMeters/2,profile.mountHeightMeters],f,right:[-f[1],f[0],0]}}));
function generate(kind,fps,gap,noise,seed,mirror=false){
 let z=seed;const rand=()=>{z=(Math.imul(z,1664525)+1013904223)>>>0;return(z/4294967296-.5)*2;};
 const camera=cams.find(c=>c.camera===(mirror?'Л2':'П2')),t0=.5;
 const pos=t=>{const d=t-t0;
  let p;
  if(kind==='glass')p=[9.9675+(d<0?5:-3.5)*d,17+.7*d,1.3+.5*d-4.905*d*d];
  else if(kind==='inside')p=[8.5+(d<0?4:-2.8)*d,15+.56*d,1.19+.4*d-4.905*d*d];
  else if(kind==='back')p=[5+.7*d,19.9675+(d<0?8:-5)*d,1.3+.5*d-4.905*d*d];
  else p=[9+.7*d,17+3*d,1.3+.5*d-4.905*d*d];
  return mirror?[p[0],20-p[1],p[2]]:p;
 };
 const fs=[],all=[];const mid=fps/2,half=Math.max(1,Math.floor(gap*fps/2));
 for(let i=mid-Math.floor(.23*fps);i<=mid+Math.floor(.23*fps);i++){
  const t=i/fps,p=pos(t),v=[p[1]-10,p[0]-5,p[2]],D=v.map((x,j)=>x-camera.origin[j]),depth=dot(D,camera.f);
  const u=profile.width/2+fx*dot(D,camera.right)/depth+noise*rand(),q=profile.height/2-fy*D[2]/depth+noise*rand();
  const rays=[];
  if(depth>.045&&u>=0&&u<profile.width&&q>=0&&q<profile.height&&Math.abs(i-mid)>=half){
   const h=(u-profile.width/2)/fx,vert=(profile.height/2-q)/fy;
   rays.push({camera:camera.camera,side:camera.side,origin:camera.origin,direction:[camera.f[0]+h*camera.right[0],camera.f[1]+h*camera.right[1],vert],angularSigma:Math.max(.15,noise/Math.sqrt(3))/Math.min(fx,fy)});
  }
  const f={t,rayEvidence:rays};all.push(f);if(rays.length)fs.push(f);
 }
 const anchorFrames=[];
 const pre=fs.filter(f=>f.t<t0),peer=cams.find(c=>c.side===camera.side&&c.camera!==camera.camera);
 for(let i=Math.ceil((pre[0]?.t??0)*fps)-1;i>=Math.ceil((pre[0]?.t??0)*fps)-Math.floor(.10*fps);i--){
  const t=i/fps;if(t>=pre[0].t-1e-8)continue;
  const p=pos(t),v=[p[1]-10,p[0]-5,p[2]],rayEvidence=[];
  for(const cam of [camera,peer]){
   const D=v.map((x,j)=>x-cam.origin[j]),depth=dot(D,cam.f);
   const u=profile.width/2+fx*dot(D,cam.right)/depth+noise*rand(),q=profile.height/2-fy*D[2]/depth+noise*rand();
   if(depth<=.045||u<0||u>=profile.width||q<0||q>=profile.height)continue;
   const h=(u-profile.width/2)/fx,vert=(profile.height/2-q)/fy;
   rayEvidence.push({camera:cam.camera,side:cam.side,origin:cam.origin,direction:[cam.f[0]+h*cam.right[0],cam.f[1]+h*cam.right[1],vert],angularSigma:Math.max(.15,noise/Math.sqrt(3))/Math.min(fx,fy)});
  }
  if(rayEvidence.length!==2)break;anchorFrames.unshift({t,rayEvidence});
 }
 return {pre,post:fs.filter(f=>f.t>t0),frames:all,anchorFrames,truth:pos(t0)};
}
function run(){
 const rows=[];
 for(const kind of ['glass','back','inside','flight'])for(const fps of [60,120])for(const gap of [.04,.08,.16])for(const noise of [.15,.5,1.5])for(const seed of [71,931]){
  const x=generate(kind,fps,gap,noise,seed),o=fitMonoGlass(x.pre,x.post),base=fitGlassRays(x.pre,x.post);
  const hit=o.status==='conditional_glass',target=kind==='glass'||kind==='back',correct=target&&hit&&o.surface===(kind==='glass'?'side10':'back20')&&Math.abs(o.t-.5)<=.04;
  if(hit&&(o.confirmed||o.scoreEligible||o.immSeedEligible||o.depthIdentified))throw Error('unsafe mono evidence');
  rows.push({kind,fps,gap,noise,seed,status:o.status,baseline:base.status,conditional:hit,interiorCompetes:o.interiorCompetes??null,error:hit?norm(o.xyz.map((v,i)=>v-x.truth[i])):null,timeError:hit?Math.abs(o.t-.5):null,correct:correct&&norm(o.xyz.map((v,i)=>v-x.truth[i]))<=.25});
 }
 const summary=Object.fromEntries(['glass','back','inside','flight'].map(k=>{const r=rows.filter(x=>x.kind===k);return [k,{count:r.length,conditional:r.filter(x=>x.conditional).length,correct:r.filter(x=>x.correct).length,interiorCompetes:r.filter(x=>x.interiorCompetes).length,baselineHypotheses:r.filter(x=>x.baseline==='hypothesis').length,status:r.reduce((s,x)=>(s[x.status]=(s[x.status]??0)+1,s),{})}];}));
 return {profile,summary,rows,limitations:['Synthetic projected rays from a single physical camera within nominal sensor FOV, not B0224 pixel detections.','Assumed wall identifies scale only conditionally; interior impulses can produce similar image tracks.','No automatic score, no confirmed impact or IMM initialization.','Fixed nominal geometry, two deterministic noise seeds; no real contact labels.']};
}
if(require.main===module)console.log(JSON.stringify(run(),null,2));
module.exports={generate,run};