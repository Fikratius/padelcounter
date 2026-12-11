'use strict';
const {standAPI,samples,geom,classify,lens,sinAngle}=require('./sweep');
const rad=Math.PI/180;
function pair(c,side){
 return [c.a,c.b].map((l,i)=>{
  const k=i===0?-1:1,a=l.yaw*rad,f={x:side*Math.cos(a),y:k*Math.sin(a),z:0};
  return {id:side+':'+i,s:side,position:{x:-side*.045,y:k*c.baseline/2,z:.76},forward:f,right:{x:-f.y,y:f.x,z:0},lens:lens(l.width,l.fov)};
 });
}
function sigma(a,b,l,r,angle){return angle?Math.hypot(a.range*.5/Math.min(l.fx,l.fy),b.range*.5/Math.min(r.fx,r.fy))/angle:Infinity;}
const cfg=(baseline,wa,fa,ya,wb,fb,yb)=>({baseline,a:{width:wa,fov:fa,yaw:ya},b:{width:wb,fov:fb,yaw:yb}});
const key=c=>JSON.stringify(c);
const id=c=>[c.baseline,c.a.width,c.a.fov,c.a.yaw,c.b.width,c.b.fov,c.b.yaw].join('/');
function bandwidth(c,fps){return 2*(c.a.width**2+c.b.width**2)*.625*fps/1e6;}
function count(){return {total:0,monoOrStereo:0,stereo:0,usable:0,nearTotal:0,nearMono:0,nearUsable:0,farTotal:0,farMono:0,farUsable:0,endTotal:0,endUsable:0};}
function runSet(api,s,configs){
 // Cache each optical center + yaw geometry for one baseline at a time.
 const rows=[];
 for(const base of [...new Set(configs.map(c=>c.baseline))]){
  const list=configs.filter(c=>c.baseline===base),counts=list.map(count);
  const defs=[...new Map(list.flatMap(c=>pair(c,1).map((cam,i)=>[i+':'+cam.forward.y,cam]))).entries()];
  for(const row of s.rows){
   const side=row.p.x>=0?1:-1,cache=new Map();
   for(const [k,cam] of defs){
    const c=side===1?cam:{...cam,s:side,position:{...cam.position,x:-side*.045},forward:{...cam.forward,x:-cam.forward.x},right:{...cam.right,y:-cam.right.y}};
    cache.set(k,geom(api,c,row));
   }
   for(let j=0;j<list.length;j++){
    const c=list[j],a=cache.get('0:'+(-Math.sin(c.a.yaw*rad))),b=cache.get('1:'+Math.sin(c.b.yaw*rad));
    const l=lens(c.a.width,c.a.fov),r=lens(c.b.width,c.b.fov),x=classify(a,l),y=classify(b,r);
    const mono=x.qualified||y.qualified,stereo=x.qualified&&y.qualified,angle=stereo?sinAngle(a,b):0;
    const good=stereo&&angle>=.015&&sigma(a,b,l,r,angle)<=.25,m=counts[j];
    m.total++;m.monoOrStereo+=+mono;m.stereo+=+stereo;m.usable+=+good;
    if(row.net){m.nearTotal++;m.nearMono+=+mono;m.nearUsable+=+good;}
    if(row.far){m.farTotal++;m.farMono+=+mono;m.farUsable+=+good;}
    if(row.terminal){m.endTotal++;m.endUsable+=+good;}
   }
  }
  for(let j=0;j<list.length;j++){
   const m=counts[j],c=list[j];rows.push({id:id(c),config:c,...m,monoPct:100*m.monoOrStereo/m.total,usablePct:100*m.usable/m.total,nearMonoPct:100*m.nearMono/m.nearTotal,nearPct:100*m.nearUsable/m.nearTotal,farMonoPct:100*m.farMono/m.farTotal,farPct:100*m.farUsable/m.farTotal,endPct:100*m.endUsable/m.endTotal,rawMonoMBps120:bandwidth(c,120)});
  }
 }
 return rows;
}
function run(runtime){
 const api=standAPI(runtime),s=samples(api,42,20),cs=[];
 for(const b of [.2,.3,.4])for(const w of [1280,2560,3840])for(const f of [90,110,130,150])for(const n of [60,75,90,110]){
  if(n>f)continue;
  for(const y of [0,14])cs.push(cfg(b,w,f,y,w,n,0));
 }
 for(const b of [.2,.3,.4])for(const f of [110,130,150])for(const n of [60,75,90,110])for(const y of [0,14])cs.push(cfg(b,1280,f,y,3840,n,0));
 const controls=[cfg(.12,1280,110,25,1280,110,25),cfg(.3,2560,110,0,2560,110,0),cfg(.3,3840,130,0,3840,130,0),cfg(.3,2560,130,0,2560,130,0)];
 const all=[...new Map([...cs,...controls].map(c=>[key(c),c])).values()];
 const rows=runSet(api,s,all),rank=(a,b)=>b.usablePct-a.usablePct||b.endPct-a.endPct;
 const asym=rows.filter(r=>r.config.a.fov!==r.config.b.fov||r.config.a.width!==r.config.b.width||r.config.a.yaw!==r.config.b.yaw);
 const top=[...new Map([...controls,...[1280,2560,3840].map(w=>asym.filter(r=>r.config.a.width===w&&r.config.b.width===w).sort(rank)[0].config),asym.filter(r=>r.config.a.width!==r.config.b.width).sort(rank)[0].config,asym.filter(r=>r.rawMonoMBps120<=1966.08).sort((a,b)=>b.nearMonoPct-a.nearMonoPct)[0].config].map(c=>[key(c),c])).values()];
 const validation=runSet(api,samples(api,137,120),top);
 return {search:{seed:42,fps:20,frames:s.rows.length,points:s.points,rows},validation:{seed:137,fps:120,rows:validation},limitations:['Same synthetic trajectories and five-ray model as first experiment; no pixels or actual optics.','Same-side two cameras only. Independent horizontal/vertical rectilinear FOV; vertical 90 degrees even for narrow horizontal lens, not a sensor SKU.','Asymmetric pixel uncertainty uses each camera focal length. Criteria: 4px diameter, 3/5 visible rays, blur <= diameter, .5px assumed error, sin(angle)>=.015 and sigma<=.25m.','Mono coverage is not 3D or scoring coverage.','Layout search uses seed 42, validation seed 137; same simulator, not independent real matches.','Mixed resolution is not an equal bandwidth comparison to identical 2560 cameras.']};
}
module.exports={run,runSet,pair,cfg,id};
if(require.main===module){
 const fs=require('node:fs'),path=require('node:path');
 const r=run(fs.readFileSync(path.resolve(__dirname,'../../src/blocks/01-runtime.js'),'utf8'));
 fs.writeFileSync(process.argv[2]??'asymmetric-results.json',JSON.stringify(r,null,2)+'\n');
 console.log('ASYMMETRIC '+JSON.stringify({count:r.search.rows.length,validation:r.validation.rows}));
}
