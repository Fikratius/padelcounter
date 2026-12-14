'use strict';
const fs=require('node:fs');
const {run,monoFit,scan}=require('./ray_contact_lab');
const {suite,base,cameras,rays}=require('./optics_parameter_lab');
function main(input,out){
 const grid=JSON.parse(fs.readFileSync(input)),cfg=grid.best.compact.cfg;
 const compact=run(cfg,suite([-.4,1.2])),baseline=run(base,suite([-.4,1.2]));
 const g={...base,face:.045},cs=cameras(g),mono=[];
 for(const [name,start,v] of [['near',[5,12,1.6],[.6,3,2]],['far',[5,17,1.8],[.8,2,2]],['lateral',[3,13,1.6],[2,1.5,2]]]){
  const points=Array.from({length:31},(_,i)=>{const t=i*.02,p=start.map((x,j)=>x+t*v[j]-(j===2?4.905*t*t:0));return {t,p,rs:rays(cs,p,[],g).filter(q=>q.camera==='1:0')};});
  const fit=monoFit(points);
  mono.push({name,rayFrames:points.filter(q=>q.rs.length).length,accepted:fit.length,correct:fit.filter(q=>Math.hypot(...q.xyz.map((x,j)=>x-points.find(p=>p.t===q.t).p[j]))<=.25).length,contacts:scan(points,()=>({players:[]})).length});
 }
 fs.writeFileSync(out,JSON.stringify({compact,baseline,mono,scoreEligible:false},null,2));
 console.log(JSON.stringify({compact:compact.summary,baseline:baseline.summary,mono}));
}
main(...process.argv.slice(2));
