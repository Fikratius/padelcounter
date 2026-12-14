'use strict';
const {smoothFixedLag}=require('../../engine/vision/fixed-lag');
const {runMultimodal}=require('../../engine/integration/multimodal');
const {generate}=require('./depth_mixture_ab');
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
  const q=smoothFixedLag(fs);
  if(q.positions.some(p=>p.observed||p.confirmed||p.scoreEligible)||q.contacts.some(e=>e.confirmed||e.scoreEligible))throw Error('unsafe archive revision');
  rows.push({id,set,frames:fs.length,mono:fs.filter(f=>f.rayEvidence.length===1).length,revisions:q.positions.length,contacts:q.contacts.length,windows:q.windows.length,status:q.status});
 }
 for(const r of A.rows){const m=r.modes['0.12'];if(m.tested)check(r.id,'sw11',m.frames);}
 for(const r of B.rows){const m=r.compare['25'];if(Array.isArray(m.packed))check(r.id,'sw14',m.packed);}
 const totals=Object.fromEntries(['frames','mono','revisions','contacts','windows'].map(k=>[k,rows.reduce((s,r)=>s+r[k],0)]));totals.clips=rows.length;totals.status={};for(const r of rows)for(const [k,v] of Object.entries(r.status))totals.status[k]=(totals.status[k]??0)+v;
 const x=generate({kind:'floor',fps:120,drop:.4,noise:.15}),opts={immOptions:{depthMixture:true}},a=runMultimodal({frames:x.frames,...opts}),b=runMultimodal({frames:x.frames,...opts,fixedLagResearch:true});
 if(JSON.stringify(a.trajectory)!==JSON.stringify(b.trajectory)||JSON.stringify(a.contacts)!==JSON.stringify(b.contacts)||JSON.stringify(a.contactGuidedTrajectory)!==JSON.stringify(b.contactGuidedTrajectory)||!b.fixedLag.positions.length||b.scoreEligible)throw Error('integration regression');
 const ready=b.fixedLag.positions[0].readyAt,prefix=runMultimodal({frames:x.frames.filter(f=>f.t<ready-1e-8),...opts,fixedLagResearch:true});
 if(prefix.fixedLag.positions.length||prefix.fixedLag.contacts.length)throw Error('premature integration output');
 return {profile,totals,rows,checks:{unchangedForwardTrajectory:true,unchangedContacts:true,unchangedGuidedTrajectory:true,syntheticRevisions:b.fixedLag.positions.length,syntheticContacts:b.fixedLag.contacts.length,noPrematureOutput:true},limitations:['Historical virtual optical packets, not sensor pixels or independently marked ball truth. No full game score verification.','Only revision windows with earlier and returning pairs are eligible.']};
}
if(require.main===module)console.log(JSON.stringify(run(require('../../src/blocks/07-sw11Data.json'),require('../../src/blocks/11-sw14Data.json')),null,2));
module.exports={run};
