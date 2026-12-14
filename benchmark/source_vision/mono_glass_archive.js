'use strict';
const {scanMonoGlass}=require('../../engine/vision/mono-glass-fit');
const {runMultimodal}=require('../../engine/integration/multimodal');
const {generate}=require('./mono_glass_ab');
const profile=require('./original-profile.json');
const a=profile.yawDegrees*Math.PI/180,th=Math.tan(profile.hfov*Math.PI/360),tv=Math.tan(profile.vfov*Math.PI/360);
const cams=[1,-1].flatMap(side=>[-1,1].map((y,i)=>{const f=[side*Math.cos(a),y*Math.sin(a),0];return {camera:(side===1?'П':'Л')+(i+1),side,origin:[-side*.045,y*profile.baselineMeters/2,profile.mountHeightMeters],f,right:[-f[1],f[0],0]}}));
const by=new Map(cams.map(c=>[c.camera,c]));
function run(A,B){
 const rows=[];
 function check(id,set,frames){
  const fs=frames.map(f=>({t:f.t,rayEvidence:f.observations.filter(o=>by.has(o.id)&&Number.isFinite(o.u)&&Number.isFinite(o.v)&&o.u>=0&&o.u<profile.width&&o.v>=0&&o.v<profile.height).map(o=>{
   const c=by.get(o.id),h=(2*o.u/profile.width-1)*th,z=(1-2*o.v/profile.height)*tv;
   return {camera:c.camera,side:c.side,origin:c.origin,direction:[c.f[0]+h*c.right[0],c.f[1]+h*c.right[1],z],angularSigma:.0005};
  })}));
  const q=scanMonoGlass(fs),counts={id,set,frames:fs.length,monoFrames:fs.filter(f=>f.rayEvidence.length===1).length,events:q.events.length,anchored:q.events.filter(e=>e.anchorRayCount>0).length,status:q.status};
  if(q.events.some(e=>e.confirmed||e.scoreEligible||e.immSeedEligible))throw Error('unsafe archive output');
  rows.push(counts);
 }
 for(const r of A.rows){const m=r.modes['0.12'];if(m.tested)check(r.id,'sw11',m.frames);}
 for(const r of B.rows){const m=r.compare['25'];if(Array.isArray(m.packed))check(r.id,'sw14',m.packed);}
 const totals=Object.fromEntries(['frames','monoFrames','events','anchored'].map(k=>[k,rows.reduce((s,r)=>s+r[k],0)]));totals.clips=rows.length;totals.status={};for(const r of rows)for(const [k,v] of Object.entries(r.status))totals.status[k]=(totals.status[k]??0)+v;
 const x=generate('glass',120,.08,.15,71),frames=[...x.anchorFrames,...x.frames],opts={minGap:.025,arcSpan:.22};
 const a=runMultimodal({frames}),b=runMultimodal({frames,monoGlassResearch:opts});
 if(JSON.stringify(a.trajectory)!==JSON.stringify(b.trajectory)||JSON.stringify(a.contacts)!==JSON.stringify(b.contacts)||b.monoGlass.events.some(e=>e.confirmed||e.immSeedEligible||e.scoreEligible)||!b.monoGlass.events.length)throw Error('integration regression or vacuous test');
 const last=frames.at(-1).t;if(b.monoGlass.events.some(e=>e.readyAt>last+1e-8||e.readyAt<e.timeInterval[1]))throw Error('readiness failure');
 return {profile,totals,rows,checks:{unchangedPrimaryTrajectory:true,unchangedContacts:true,conditionalSyntheticEvents:b.monoGlass.events.length,anchoredSyntheticEvents:b.monoGlass.events.filter(e=>e.anchorRayCount>0).length,readiness:true},limitations:['Historical virtual optical packets derived from source-video tracks, no measured B0224 pixels or independent contact labels.','Archive runs default missing-interval scanner; continuously visible events not comprehensively tested.','Conditional mono outputs not passed to IMM seeds or scoring.']};
}
if(require.main===module)console.log(JSON.stringify(run(require('../../src/blocks/07-sw11Data.json'),require('../../src/blocks/11-sw14Data.json')),null,2));
module.exports={run};
