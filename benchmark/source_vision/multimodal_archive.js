'use strict';
const {runMultimodal}=require('../../engine/integration/multimodal');
const {createIMMFlightTracker}=require('../../engine/vision/imm-flight');
const profile=require('./original-profile.json');
const a=profile.yawDegrees*Math.PI/180,th=Math.tan(profile.hfov*Math.PI/360),tv=Math.tan(profile.vfov*Math.PI/360);
const cameras=[1,-1].flatMap(s=>[-1,1].map((y,i)=>{const f=[s*Math.cos(a),y*Math.sin(a),0];return {id:(s===1?'П':'Л')+(i+1),s,position:[-s*.045,y*profile.baselineMeters/2,profile.mountHeightMeters],forward:f,right:[-f[1],f[0],0]}}));
const by=new Map(cameras.map(c=>[c.id,c]));
function run(A,B){
 const rows=[];
 function check(id,set,frames){
  const fs=frames.map(f=>({t:f.t,rayEvidence:f.observations.filter(o=>by.has(o.id)&&Number.isFinite(o.u)&&Number.isFinite(o.v)&&o.u>=0&&o.u<=profile.width&&o.v>=0&&o.v<=profile.height).map(o=>{
   const c=by.get(o.id),h=(2*o.u/profile.width-1)*th,z=(1-2*o.v/profile.height)*tv;
   return {camera:c.id,side:c.s,origin:c.position,direction:[c.forward[0]+h*c.right[0],c.forward[1]+h*c.right[1],z],angularSigma:.0005};
  })}));
  const plain=createIMMFlightTracker({temporal:true}),baseline=fs.map(f=>plain.step(f)),o=runMultimodal({frames:fs,cameras,calibration:profile});
  if(o.confirmed||o.scoreEligible||o.contacts.some(e=>e.confirmed||e.scoreEligible||e.acoustic)||o.trajectory.some(e=>e.confirmed||e.identityCertified)||o.contactGuidedTrajectory.some(e=>e.confirmed||e.observed))throw Error('unsafe archive output');
  for(let i=0;i<baseline.length;i++){
   const a=baseline[i],b=o.trajectory[i];
   if(a.status!==b.status||JSON.stringify(a.xyz)!==JSON.stringify(b.xyz)||a.trackId!==b.trackId)throw Error('baseline state changed without extra evidence');
  }
  rows.push({id,set,frames:fs.length,rayFrames:fs.filter(f=>f.rayEvidence.length).length,trajectoryFrames:o.trajectory.filter(r=>r.xyz).length,contactGuidedFrames:o.contactGuidedTrajectory.filter(r=>r.xyz).length,contacts:o.contacts.length,modelSeeds:o.contactModelSeeds,status:o.glassStatus});
 }
 for(const r of A.rows){const m=r.modes['0.12'];if(m.tested)check(r.id,'sw11',m.frames);}
 for(const r of B.rows){const m=r.compare['25'];if(Array.isArray(m.packed))check(r.id,'sw14',m.packed);}
 const totals=Object.fromEntries(['frames','rayFrames','trajectoryFrames','contactGuidedFrames','contacts','modelSeeds'].map(k=>[k,rows.reduce((s,r)=>s+r[k],0)]));totals.clips=rows.length;totals.status={};for(const r of rows)for(const [k,v] of Object.entries(r.status))totals.status[k]=(totals.status[k]??0)+v;
 // Exercise the new IMM initialization path with explicit bounded uncertainty.
 const tr=createIMMFlightTracker({temporal:true});tr.step({t:1,rayEvidence:[]});
 const bad=tr.seedGlassModel({t:1,xyz:[5,19,1],velocity:[0,-5,0],positionSigma:.8,velocitySigma:1});
 const good=tr.seedGlassModel({t:1,xyz:[5,19,1],velocity:[0,-5,0],positionSigma:.12,velocitySigma:1});
 const overwrite=tr.seedGlassModel({t:1,xyz:[5,19,1],velocity:[0,-5,0],positionSigma:.12,velocitySigma:1}),next=tr.step({t:1.02,rayEvidence:[]});
 if(bad||!good||good.observed||good.confirmed||overwrite||next.observed||next.confirmed||!next.xyz)throw Error('glass model seed guard failed');
 return {profile,totals,rows,baselineUnchanged:true,seedControl:{highUncertaintyRejected:!bad,boundedSeed:!!good,overwriteRejected:!overwrite,modelCoast:!!next.xyz},limitations:['Historical virtual optical packets only; no raw pixels or PCM supplied.','Unchanged IMM output verified frame by frame without new evidence.','No true match labels or score validation.','Seed control uses an artificial bounded model state, not recovered real glass contact.']};
}
if(require.main===module)console.log(JSON.stringify(run(require('../../src/blocks/07-sw11Data.json'),require('../../src/blocks/11-sw14Data.json')),null,2));
module.exports={run};
