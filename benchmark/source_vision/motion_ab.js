'use strict';
const fs=require('node:fs'),path=require('node:path');
const {runSwoosh}=require('../../engine/index');
const [inp,out]=process.argv.slice(2);
const d=JSON.parse(fs.readFileSync(inp));const result=[];
for(const s of d.segments){
 const r=runSwoosh({mode:'rate-aware',sourceFrames:s.frames,sourceDelay:s.sourceDelay});
 const byFrame=new Map(s.frames.map(f=>[f.frame,f]));
 const predictions=r.mht.map(p=>({p,source:byFrame.get(p.frame)?.candidates.find(c=>c.xyz.every((x,j)=>x===p.xyz[j]))??null}));
 result.push({id:s.id,split:s.split,clock:s.clock,variant:s.variant,offset:s.offset,frames:s.frames.length,published:predictions.length,contacts:r.contacts.length,points:0,predictions});
}
// Save predictions before loading the reference.
fs.writeFileSync(out,JSON.stringify(result));
const refs={};
for(const split of ['real13','real15'])refs[split]=JSON.parse(fs.readFileSync(path.join(__dirname,'../../research/padelvic-pilot',split,'anchors.json')));
function index(rows){
 const idx={1:new Map(),2:new Map()};
 for(const p of rows){
  if(!p)continue;
  for(const [cam,frame,xy] of [[1,p.frame,p.a],[2,p.gopro_frame,p.b]]){
   if(!idx[cam].has(frame))idx[cam].set(frame,[]);idx[cam].get(frame).push(xy);
  }
 }
 return idx;
}
const stats=result.map((r,i)=>{
 const row={...r};delete row.predictions;
 const ref=refs[r.split]?.[r.id];
 if(!ref){const near=r.predictions.filter(z=>Math.abs(z.p.t-36.9)<=.5);return {...row,knownPointTime:36.9,nearSource:near.map(z=>({t:z.p.t,xyz:z.p.xyz})),correctPoint:false};}
 const all=index(d.segments[i].frames.flatMap(f=>f.candidates)),selected=index(r.predictions.map(z=>z.source));
 let marks=0,oracle=0,correct=0,wrong=0,missing=0;
 for(const [cam,ms] of Object.entries(ref))for(const [f,x,y] of ms){
  marks++;const hit=qs=>qs?.some(q=>Math.hypot(q[0]-x,q[1]-y)<=15);
  if(hit(all[cam].get(f)))oracle++;
  const q=selected[cam].get(f);if(hit(q))correct++;else if(q?.length)wrong++;else missing++;
 }
 return {...row,marks,oracle,correct,wrong,missing};
});
const total={};for(const r of stats.filter(r=>r.marks)){const k=[r.split,r.clock,r.variant].join('/');const q=total[k]??={marks:0,oracle:0,correct:0,wrong:0,missing:0,published:0};for(const name of Object.keys(q))q[name]+=r[name];}
const report={stats,total,limitations:['15-pixel tolerance in 1500px calibration coordinates.','real15 is additional previously inspected material, not a fully independent held-out test.','Prior offsets may reflect manual review; zero-clock ablation is not verified synchronization.','No score labels used for inference.']};
fs.writeFileSync(out+'.audit.json',JSON.stringify(report,null,2));console.log('MOTION_AB '+JSON.stringify(report));
