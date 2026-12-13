'use strict';
const fs=require('node:fs'),path=require('node:path');
const {runSwoosh}=require('../../engine/index');
const {surfaceEvidence}=require('./events');
const [input,output]=process.argv.slice(2);
const d=JSON.parse(fs.readFileSync(input,'utf8'));
const rows=[];
for(const seg of d.segments){
 const row={id:seg.id,frames:seg.frames.length,modes:{}},byFrame=new Map(seg.frames.map(f=>[f.frame,f]));
 for(const mode of ['v2','adaptive','rate-aware']){
  const r=runSwoosh({mode,sourceFrames:seg.frames,sourceDelay:seg.sourceDelay});
  const provenance=r.mht.map(p=>({p,source:byFrame.get(p.frame)?.candidates.find(c=>c.xyz.every((x,j)=>x===p.xyz[j]))??null}));
  row.modes[mode]={published:r.mht.length,contacts:r.contacts,surfaceEvidence:surfaceEvidence(provenance),status:r.fip.status,reason:r.fip.reason,provenance};
 }
 rows.push(row);
}
const result={source:d.source,rows,points:[],complete:false,limitations:['Source camera replay; not projection into physical SWOOSH.','MHT observations and contact candidates are not verified FIP events.','No stable-team mapping or complete sensor coverage.']};
fs.writeFileSync(output,JSON.stringify(result));
console.log('SOURCE_REPLAY '+JSON.stringify(rows.map(r=>({id:r.id,frames:r.frames,modes:Object.fromEntries(Object.entries(r.modes).map(([m,q])=>[m,{published:q.published,contacts:q.contacts.length,surfaceEvidence:q.surfaceEvidence.length,status:q.status}]))}))));
if(d.source==='archived_native_pixel_candidates'){
 const anchors=JSON.parse(fs.readFileSync(path.join(__dirname,'../../research/padelvic-pilot/real13/anchors.json'),'utf8'));
 const audit=rows.map(r=>({id:r.id,modes:Object.fromEntries(Object.entries(r.modes).map(([mode,q])=>{
  const idx={1:new Map(),2:new Map()};
  for(const z of q.provenance){const c=z.source;if(!c)continue;idx[1].set(c.frame,c.a);idx[2].set(c.gopro_frame,c.b);}
  let correct=0,wrong=0,missing=0;
  for(const [cam,marks] of Object.entries(anchors[r.id]))for(const [f,x,y] of marks){
   const p=idx[cam].get(f);if(!p)missing++;else if(Math.hypot(x-p[0],y-p[1])<=15)correct++;else wrong++;
  }
  return [mode,{correct,wrong,missing}];
 }))}));
 fs.writeFileSync(output+'.audit.json',JSON.stringify(audit));console.log('SOURCE_TRACK_AUDIT '+JSON.stringify(audit));
}
