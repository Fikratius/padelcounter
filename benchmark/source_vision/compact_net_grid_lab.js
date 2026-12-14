'use strict';
// Spatial upper-bound diagnostic, independent of the rally paths.
// Only same-half pair rays, no fictitious additional viewpoints.
const fs=require('node:fs');
const {base,cameras,rays,stereo,measure,suite}=require('./optics_parameter_lab');
const norm=a=>Math.hypot(...a);
function grid(cfg){
 const cs=cameras(cfg),counts={frames:0,any:0,stereo:0,contact:0,contactAny:0,contactStereo:0,high:0,highAny:0};
 for(const side of [-1,1])for(const x of [.25,.75,1.5,2.5,3.5,4.5,5,5.5,6.5,7.5,8.5,9.25,9.75])for(const d of [.0325,.08,.2,.5,1])for(const z of [.1,.4,.7,.86,1.2,2]){
  const p=[x,10+side*d,z],rs=rays(cs,p,[],cfg),q=stereo(rs),ok=!!q&&norm(q.xyz.map((x,j)=>x-p[j]))<=.25;
  counts.frames++;counts.any+=+!!rs.length;counts.stereo+=+ok;
  if(d===.0325&&z<=.86){counts.contact++;counts.contactAny+=+!!rs.length;counts.contactStereo+=+ok;}
  if(z>=1.2){counts.high++;counts.highAny+=+!!rs.length;}
 }
 return counts;
}
function main(out){
 const fixtures=suite([-.8,.8]),cases=[];
 const assess=cfg=>{
  const g=grid(cfg),m=measure(cfg,fixtures),r=m.counts;
  const near=g.any/g.frames,net=g.contactAny/g.contact,contact=r.contactStereo/r.contactFrames,wall=r.byKind.wall.stereo/r.byKind.wall.frames;
  // Equal priority for near-net coverage and optical support elsewhere.
  // Keep the entire vector of tradeoffs; no score-optimal hardware claim.
  const value=.3*near+.25*net+.25*contact+.20*wall;
  return {cfg,grid:g,measure:m,value};
 };
 for(const face of [.015,.03,.045])for(const baseline of [.12,.14,.18])for(const yaw of [20,25,30,35,40,45,50])for(const pitch of [-12,0,12])for(const hfov of [110,130,150])for(const minPx of [4,3]){
  cases.push(assess({...base,face,baseline,yaw,pitch,hfov,minPx}));
 }
 cases.sort((a,b)=>b.value-a.value);
 const fixed=cases.filter(x=>x.cfg.baseline===.12&&x.cfg.hfov===110&&x.cfg.minPx===4);
 const compact=cases.filter(x=>x.cfg.baseline<=.14&&x.cfg.hfov===110&&x.cfg.minPx===4);
 const all4=cases.filter(x=>x.cfg.baseline<=.14&&x.cfg.minPx===4);
 const best={baseline:assess(base),face:assess({...base,face:.045}),fixed:fixed[0],compact:compact[0],all4:all4[0],relaxed:cases[0]};
 fs.writeFileSync(out,JSON.stringify({cases:cases.length,best,top:cases.slice(0,20),limitations:['No housing or actual net deformation, no players in the spatial grid.','The exact optical mounting at 15-45mm from net plane is not mechanically validated.','Nominal pinhole lens model only. Grid is not an empirical distribution of ball locations.'],scoreEligible:false},null,2));
 for(const [k,q] of Object.entries(best))console.log(k,JSON.stringify({cfg:q.cfg,grid:q.grid,counts:q.measure.counts,value:q.value}));
}
if(require.main===module)main(process.argv[2]);
module.exports={grid};
