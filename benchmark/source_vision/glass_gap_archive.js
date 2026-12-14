'use strict';
const {uniqueStereo}=require('../../engine/vision/ray-flight');
const {bridge}=require('./glass_gap_audio');
const profile=require('./original-profile.json');
function audit(A,B){
 const cameras=new Map(),ang=profile.yawDegrees*Math.PI/180,th=Math.tan(profile.hfov*Math.PI/360),tv=Math.tan(profile.vfov*Math.PI/360);
 for(const [side,y,id] of [[1,-1,'П1'],[1,1,'П2'],[-1,-1,'Л1'],[-1,1,'Л2']]){
  const f=[side*Math.cos(ang),y*Math.sin(ang),0];
  cameras.set(id,{side,origin:[-side*.045,y*profile.baselineMeters/2,profile.mountHeightMeters],f,right:[-f[1],f[0],0]});
 }
 const rows=[];
 function check(id,set,frames){
  const q={id,set,frames:frames.length,rayFrames:0,stereo:0,preciseStereo:0,gaps08to24:0,gaps10to24:0,eligible:0,baseline:0,extended:0,events:[]};
  const obs=[];
  for(const f of frames){
   const rays=f.observations.filter(o=>cameras.has(o.id)&&Number.isFinite(o.u)&&Number.isFinite(o.v)&&o.u>=0&&o.u<=profile.width&&o.v>=0&&o.v<=profile.height).map(o=>{
    const c=cameras.get(o.id),h=(2*o.u/profile.width-1)*th,z=(1-2*o.v/profile.height)*tv;
    return {camera:o.id,side:c.side,origin:c.origin,direction:[c.f[0]+h*c.right[0],c.f[1]+h*c.right[1],z],angularSigma:.0005};
   });
   q.rayFrames+=+(rays.length>0);
   const p=uniqueStereo(rays);
   if(p){q.stereo++;if(p.sigma<=.15)q.preciseStereo++;obs.push({t:f.t,xyz:p.xyz,sigma:p.sigma,observed:true});}
  }
  for(let k=1;k<obs.length;k++){
   const gap=obs[k].t-obs[k-1].t;if(gap<.08-1e-8||gap>.24+1e-8)continue;
   q.gaps08to24++;q.gaps10to24+=+(gap>.10+1e-8);
   if(k<5||obs.length-k<5)continue;
   const a=obs.slice(k-5,k),b=obs.slice(k,k+5);
   if(![a,b].every(v=>v.every((p,i)=>p.sigma<=.15&&(!i||p.t-v[i-1].t<=.05+1e-8))))continue;
   q.eligible++;
   const old=bridge(a,b,{maxGap:.10}),next=bridge(a,b);
   q.baseline+=+!!old;q.extended+=+!!next;if(next)q.events.push(next);
  }
  rows.push(q);
 }
 for(const r of A.rows){const m=r.modes['0.12'];if(m.tested)check(r.id,'sw11',m.frames);}
 for(const r of B.rows){const m=r.compare['25'];if(Array.isArray(m.packed))check(r.id,'sw14',m.packed);}
 const keys=['frames','rayFrames','stereo','preciseStereo','gaps08to24','gaps10to24','eligible','baseline','extended'];
 const totals=Object.fromEntries(keys.map(k=>[k,rows.reduce((s,r)=>s+r[k],0)]));
 return {profile,clips:rows.length,totals,rows,limitations:['Historical virtual optical packets derived from original Panasonic/GoPro source trajectories; not measured B0224 imagery.','Only archived packets; no invented rays or interpolation.','Stereo sigma uses existing 0.0005 rad proxy, not calibrated sensor uncertainty.','No contact recall estimate without independent reference or eligible arcs.','No confirmed scoring changes.']};
}
if(require.main===module)console.log(JSON.stringify(audit(require('../../src/blocks/07-sw11Data.json'),require('../../src/blocks/11-sw14Data.json')),null,2));
module.exports={audit};
