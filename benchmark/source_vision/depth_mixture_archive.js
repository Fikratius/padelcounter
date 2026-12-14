'use strict';
const {createIMMFlightTracker}=require('../../engine/vision/imm-flight');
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
  const track=depthMixture=>{const tr=createIMMFlightTracker({temporal:true,depthMixture});return fs.map(f=>tr.step(f));};
  const base=track(false),next=track(true);
  if(next.some(o=>o.confirmed||o.identityCertified||o.hypotheses.length>24||o.depthAmbiguous&&o.xyz))throw Error('unsafe depth output');
  rows.push({id,set,frames:fs.length,mono:fs.filter(f=>f.rayEvidence.length===1).length,basePositions:base.filter(o=>o.xyz).length,nextPositions:next.filter(o=>o.xyz).length,baseRetained:base.filter(o=>o.hypotheses.length).length,nextRetained:next.filter(o=>o.hypotheses.length).length,ambiguous:next.filter(o=>o.depthAmbiguous).length,multiple:next.filter(o=>o.hypotheses.length>1).length});
 }
 for(const r of A.rows){const m=r.modes['0.12'];if(m.tested)check(r.id,'sw11',m.frames);}
 for(const r of B.rows){const m=r.compare['25'];if(Array.isArray(m.packed))check(r.id,'sw14',m.packed);}
 const totals=Object.fromEntries(['frames','mono','basePositions','nextPositions','baseRetained','nextRetained','ambiguous','multiple'].map(k=>[k,rows.reduce((s,r)=>s+r[k],0)]));totals.clips=rows.length;
 const x=generate({kind:'flight',drop:.4,noise:.15}),opts={depthMixture:true},full=runMultimodal({frames:x.frames,immOptions:opts}),prefix=runMultimodal({frames:x.frames.slice(0,40),immOptions:opts}),base=runMultimodal({frames:x.frames});
 if(JSON.stringify(prefix.trajectory)!==JSON.stringify(full.trajectory.slice(0,40)))throw Error('future leakage');
 if(full.scoreEligible||full.confirmed||full.trajectory.some(o=>o.confirmed||o.identityCertified||o.depthAmbiguous&&o.xyz)||JSON.stringify(full.contacts.map(c=>[c.t,c.xyz]))!==JSON.stringify(base.contacts.map(c=>[c.t,c.xyz])))throw Error('unsafe integration');
 if(!full.trajectory.some(o=>o.depthMixture?.count>1))throw Error('vacuous integration');
 return {profile,totals,rows,checks:{causalPrefix:true,multimodal:true,unchangedContactGeometry:true,noScoring:true},limitations:['Historical virtual optical packets, not sensor pixels or independently marked ball truth. Archive counts availability only, not accuracy.','Depth mixture remains opt-in via immOptions.depthMixture.']};
}
if(require.main===module)console.log(JSON.stringify(run(require('../../src/blocks/07-sw11Data.json'),require('../../src/blocks/11-sw14Data.json')),null,2));
module.exports={run};
