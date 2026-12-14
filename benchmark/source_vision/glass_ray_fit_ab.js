'use strict';
const {fitGlassRays}=require('../../engine/vision/glass-ray-fit');
const {uniqueStereo}=require('../../engine/vision/ray-flight');
const {bridge}=require('./glass_gap_audio');
const profile=require('./original-profile.json');
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=a=>Math.hypot(...a);
const a=profile.yawDegrees*Math.PI/180,th=Math.tan(profile.hfov*Math.PI/360),tv=Math.tan(profile.vfov*Math.PI/360),fx=profile.width/(2*th),fy=profile.height/(2*tv);
const cams=[1,-1].flatMap(side=>[-1,1].map((y,i)=>{const f=[side*Math.cos(a),y*Math.sin(a),0];return {camera:(side===1?'П':'Л')+(i+1),side,origin:[-side*.045,y*profile.baselineMeters/2,profile.mountHeightMeters],f,right:[-f[1],f[0],0]}}));
function baseline(pre,post){
 const lift=fs=>fs.flatMap(f=>{const p=uniqueStereo(f.rayEvidence);return p?[{...p,t:f.t,observed:true}]:[]});
 return bridge(lift(pre).slice(-8),lift(post).slice(0,8));
}
function simulated(kind,fps,gap,noise,mono,seed,gate){
 let z=seed;const rand=()=>{z=(Math.imul(z,1664525)+1013904223)>>>0;return(z/4294967296-.5)*2;};
 const pos=t=>{const d=t-.5;
  if(kind==='back')return [5+.7*d,19.9675+(d<0?8:-5)*d,1.3+.5*d-4.905*d*d];
  if(kind==='side')return [9.9675+(d<0?7:-4)*d,17+.7*d,1.3+.5*d-4.905*d*d];
  if(kind==='inside')return [5+.7*d,17+(d<0?8:-5)*d,1.3+.5*d-4.905*d*d];
  return [5+.7*d,17+5*d,1.3+.5*d-4.905*d*d];};
 // Use frame-aligned gap not wider than requested (avoid rounding beyond 240ms).
 const half=Math.floor(gap*fps/2),mid=fps/2,frames=[];
 for(let i=mid-Math.floor(.23*fps);i<=mid+Math.floor(.23*fps);i++){
  if(Math.abs(i-mid)<half)continue;
  const t=i/fps,p=pos(t),v=[p[1]-10,p[0]-5,p[2]],rays=[];
  for(const [j,c] of cams.entries()){
   if(c.side!==1||(mono&&((i+j)%2)))continue;
   const D=v.map((x,k)=>x-c.origin[k]),depth=dot(D,c.f);
   if(depth<=.045)continue;
   const h=dot(D,c.right)/depth+noise*rand()/fx,u=D[2]/depth+noise*rand()/fy;
   const px=.065*Math.min(fx,fy)/depth;
   if(Math.abs(h)>th||Math.abs(u)>tv||(gate&&px<4))continue;
   rays.push({camera:c.camera,side:c.side,origin:c.origin,direction:[c.f[0]+h*c.right[0],c.f[1]+h*c.right[1],u],angularSigma:Math.max(.5,noise/Math.sqrt(3))/Math.min(fx,fy)});
  }
  if(rays.length)frames.push({t,rayEvidence:rays});
 }
 return [frames.filter(f=>f.t<.5),frames.filter(f=>f.t>.5)];
}
function synthetic(){
 const rows=[];
 for(const gate of [false,true])for(const kind of ['back','side','inside','flight'])for(const fps of [60,120])for(const gap of [.08,.16,.24])for(const noise of [.5,1.5])for(const mono of [false,true]){
  const [p,q]=simulated(kind,fps,gap,noise,mono,71,gate),b=baseline(p,q),o=fitGlassRays(p,q);
  const target=kind==='back'||kind==='side',expected=kind==='back'?'back20':'side10';
  const hit=o.status==='hypothesis',correct=target&&hit&&o.surface===expected&&Math.abs(o.t-.5)<=.04;
  rows.push({gate,kind,fps,gap,actualGap:p.length&&q.length?q[0].t-p.at(-1).t:null,noise,mono,rays:[...p,...q].reduce((s,f)=>s+f.rayEvidence.length,0),status:o.status,baseline:!!b,baselineCorrect:!!b&&target&&b.surface===expected&&Math.abs(b.t-.5)<=.04,correct,wrong:hit&&!correct,t:o.t,sigma:o.sigma});
 }
 return rows;
}
function archive(A,B){
 const by=new Map(cams.map(c=>[c.camera,c])),rows=[];
 function check(id,set,frames){
  const fs=frames.flatMap(f=>{
   const rays=f.observations.filter(o=>by.has(o.id)&&Number.isFinite(o.u)&&Number.isFinite(o.v)&&o.u>=0&&o.u<=profile.width&&o.v>=0&&o.v<=profile.height).map(o=>{
    const c=by.get(o.id),h=(2*o.u/profile.width-1)*th,z=(1-2*o.v/profile.height)*tv;
    return {camera:c.camera,side:c.side,origin:c.origin,direction:[c.f[0]+h*c.right[0],c.f[1]+h*c.right[1],z],angularSigma:.0005};
   });return rays.length?[{t:f.t,rayEvidence:rays}]:[];
  });
  const result={id,set,frames:frames.length,rayFrames:fs.length,gaps:0,status:{},events:[]};
  for(let k=1;k<fs.length;k++){
   const lo=fs[k-1].t,hi=fs[k].t,gap=hi-lo;
   if(gap<.08-1e-8||gap>.24+1e-8)continue;
   result.gaps++;
   const p=fs.slice(0,k).filter(f=>lo-f.t<=.20+1e-8),q=fs.slice(k).filter(f=>f.t-hi<=.20+1e-8);
   const o=fitGlassRays(p,q);result.status[o.status]=(result.status[o.status]??0)+1;
   if(o.status==='hypothesis')result.events.push(o);
  }
  rows.push(result);
 }
 for(const r of A.rows){const m=r.modes['0.12'];if(m.tested)check(r.id,'sw11',m.frames);}
 for(const r of B.rows){const m=r.compare['25'];if(Array.isArray(m.packed))check(r.id,'sw14',m.packed);}
 return rows;
}
function report(A,B){
 const cases=synthetic(),arch=archive(A,B),summary={};
 for(const gate of [false,true]){const rows=cases.filter(x=>x.gate===gate),pos=rows.filter(x=>x.kind==='back'||x.kind==='side'),neg=rows.filter(x=>x.kind==='inside'||x.kind==='flight');
  summary[gate?'fourPixelGate':'conditionalRayAvailability']={positives:pos.length,negatives:neg.length,correct:pos.filter(x=>x.correct).length,baselineCorrect:pos.filter(x=>x.baselineCorrect).length,wrongPositive:pos.filter(x=>x.wrong).length,falseNegativeControls:neg.filter(x=>x.wrong).length,byKind:Object.fromEntries(['back','side','inside','flight'].map(k=>[k,rows.filter(x=>x.kind===k).reduce((s,x)=>(s[x.status]=(s[x.status]??0)+1,s),{})]))};
 }
 const archiveSummary={clips:arch.length,frames:arch.reduce((s,r)=>s+r.frames,0),rayFrames:arch.reduce((s,r)=>s+r.rayFrames,0),gaps:arch.reduce((s,r)=>s+r.gaps,0),status:{}};
 for(const r of arch)for(const [k,v] of Object.entries(r.status))archiveSummary.status[k]=(archiveSummary.status[k]??0)+v;
 return {profile,summary,archiveSummary,cases,archive:arch,limitations:['Synthetic geometry and uniform angular perturbations, not decoded B0224 pixels.','Conditional rays bypass only the 4px gate; actual detector recall, occlusion and blur are not modeled. FourPixelGate is a separate size-only control, not full optics simulation.','Same four camera centers, only relevant half contributes in synthetic cases.','One fixed seed per case; not statistical validation.','Archive uses historical virtual packets, lacks independently verified collision truth.','No automatic score, identity or contact certification.']};
}
if(require.main===module)console.log(JSON.stringify(report(require('../../src/blocks/07-sw11Data.json'),require('../../src/blocks/11-sw14Data.json')),null,2));
module.exports={report,simulated,baseline};
