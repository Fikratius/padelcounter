'use strict';
// Corrected one-sided housing. Mount distances, net pitch and phase
// are hypotheses pending physical measurements; no housing obstruction.
const fs=require('node:fs');
const {base,cameras,rays,stereo,suite,measure}=require('./optics_parameter_lab');
const {grid}=require('./compact_net_grid_lab');
const {run}=require('./ray_contact_lab');
const {camerasForMount}=require('../../engine/vision/observability');
const cfgFor=(side,gap=.015,depth=.06)=>({...base,mountSide:side,mountGap:gap,mountDepth:depth});
function sideStats(cfg,fixtures){
 const rig=cameras(cfg),halves={};
 for(const f of fixtures)for(let i=0;i<=Math.round(f.duration*50);i++){
  const t=i/50,p=f.xyz(t),s=Math.sign(p[1]-10);if(!s)continue;
  const c=halves[s]??={frames:0,any:0,stereo:0,nearFrames:0,nearAny:0,nearStereo:0,contactFrames:0,contactAny:0,contactStereo:0};
  const rs=rays(rig,p,f.people(t).players,cfg),q=stereo(rs);
  const ok=!!q&&Math.hypot(...q.xyz.map((x,j)=>x-p[j]))<=.25;
  c.frames++;c.any+=+!!rs.length;c.stereo+=+ok;
  if(Math.abs(p[1]-10)<1){c.nearFrames++;c.nearAny+=+!!rs.length;c.nearStereo+=+ok;}
  if(f.knots.some(k=>Math.abs(k.t-t)<=.06+1e-9)){c.contactFrames++;c.contactAny+=+!!rs.length;c.contactStereo+=+ok;}
 }
 return halves;
}
function netSides(cfg){
 const rig=cameras(cfg),counts={};
 for(const s of [-1,1]){
  const c=counts[s]={positions:0,any:0,stereo:0};
  for(const x of [.25,.75,1.5,2.5,3.5,4.5,5,5.5,6.5,7.5,8.5,9.25,9.75])for(const z of [.1,.4,.7,.86]){
   const p=[x,10+s*.0325,z],rs=rays(rig,p,[],cfg),q=stereo(rs);
   c.positions++;c.any+=+!!rs.length;c.stereo+=+!!q;
  }
 }
 return counts;
}
function main(out){
 const fixtures=suite(),hold=suite([-.8,.8]),result={};
 for(const [name,cfg] of Object.entries({legacy:base,mountPlus:cfgFor(1),mountMinus:cfgFor(-1)})){
  const a=measure(cfg,fixtures),r=run(cfg,hold);
  result[name]={cfg,geometry:cameras(cfg),measurement:a,halves:sideStats(cfg,fixtures),grid:grid(cfg),netSides:netSides(cfg),rayContact:r};
  console.log(name,JSON.stringify({counts:a.counts,halves:result[name].halves,netSides:result[name].netSides,rayContact:r.summary}));
 }
 const sensitivity=[];
 for(const gap of [.005,.015,.03])for(const depth of [.03,.06,.09])for(const pitch of [.04,.047,.05])for(const phase of [0,.5]){
  const cfg={...cfgFor(1,gap,depth),meshPitch:pitch,meshPhaseY:pitch*phase,meshPhaseZ:pitch*phase};
  sensitivity.push({cfg,measurement:measure(cfg,fixtures),halves:sideStats(cfg,fixtures),netSides:netSides(cfg)});
 }
 const c=sensitivity.map(q=>q.measurement.counts),bounds={};
 for(const key of ['any','stereo','contactAny','contactStereo','blindMax','stereoGapMax'])bounds[key]=[Math.min(...c.map(q=>q[key])),Math.max(...c.map(q=>q[key]))];
 console.log('sensitivity',sensitivity.length,JSON.stringify(bounds));
 fs.writeFileSync(out,JSON.stringify({result,sensitivity,bounds,scoreEligible:false,limitations:['Ideal pinhole rays with discrete mesh occlusion. No real product images, housing obstruction, net deformation, focus or optical scattering.','Gap 15mm and housing pupil separation 60mm are assumed, not measured. Mesh 47mm pitch and 3.2mm thread diameter assumed.','Synthetic events and conditional legal service context only, no verified score.','Two mirror placements are model options; actual video side not established.']},null,2));
}
if(require.main===module)main(process.argv[2]);
module.exports={cfgFor,sideStats,netSides};
