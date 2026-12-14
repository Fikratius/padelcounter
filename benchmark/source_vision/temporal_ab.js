'use strict';
const fs=require('node:fs'),path=require('node:path');
const {createIMMFlightTracker}=require('../../engine/vision/imm-flight'),{uniqueStereo}=require('../../engine/vision/ray-flight');
const {originalConfig,packets,synthetic,sourceRows}=require('./virtual_four');
const {standAPI,geom,classify}=require('../../research/optics-lab/sweep'),{pair}=require('../../research/optics-lab/asymmetric');
const api=standAPI(fs.readFileSync(path.resolve(__dirname,'../../src/blocks/01-runtime.js'),'utf8'));
const cams=[...pair(originalConfig,-1),...pair(originalConfig,1)],vec=p=>({x:p[1]-10,y:p[0]-5,z:p[2]});
function diagnostics(rows,ps){
 const q={frames:rows.length,any:0,one:0,two:0,usableStereo:0,cameraSamples:0,inFrame:0,visible:0,small:0,blur:0,qualified:0};
 for(let i=0;i<rows.length;i++){
  const r=rows[i],f=ps[i];q.any+=+(f.rayEvidence.length>0);q.one+=+(f.rayEvidence.length===1);q.two+=+(f.rayEvidence.length===2);q.usableStereo+=+!!uniqueStereo(f.rayEvidence);
  if(!r.xyz||!r.prev||!r.next||r.people===null)continue;
  for(const c of cams.filter(c=>c.s===Math.sign(r.xyz[1]-10))){
   q.cameraSamples++;const o=geom(api,c,{p:vec(r.xyz),p0:vec(r.prev),p1:vec(r.next),people:r.people}),z=classify(o,c.lens);
   q.inFrame+=+z.inFrame;q.visible+=+z.visible;q.small+=+(z.inFrame&&z.px<4);q.blur+=+(z.inFrame&&(z.blur===null||z.blur>z.px));q.qualified+=+z.qualified;
  }
 }
 return q;
}
function compare(rows,ps,kind){
 const modes={};
 for(const [name,opts] of [['baseline',{}],['temporal',{temporal:true}]]){
  const m=createIMMFlightTracker(opts),q={available:0,compared:0,correct25:0,temporal:0,weak:0,stereo:0,mono:0,coast:0,events:[],tracks:0},ids=new Set();
  for(let i=0;i<ps.length;i++){
   const o=m.step(ps[i]),p=rows[i].xyz;if(o.confirmed||o.identityCertified)throw Error('unsafe');
   if(o.eventHypothesis&&!q.events.some(e=>e.kind===o.eventHypothesis.kind&&Math.abs(e.t-o.eventHypothesis.t)<.03))q.events.push(o.eventHypothesis);
   if(!o.xyz)continue;
   ids.add(o.trackId);q.available++;if(o.status==='weak_stereo')q.weak++;else if(o.status in q&&typeof q[o.status]==='number')q[o.status]++;
   if(p){q.compared++;q.correct25+=+(Math.hypot(...p.map((x,j)=>x-o.xyz[j]))<=.25);}
  }
  q.tracks=ids.size;modes[name]=q;
 }
 return {kind,diagnostics:diagnostics(rows,ps),modes};
}
function main(inp,out){
 const cases=[];
 for(const fps of [60,120])for(const amp of [.5,1.5])for(const kind of ['floor','net','flythrough','sideGlass','backGlass','farFlight']){
  let rows=synthetic(kind==='sideGlass'?'wall_or_fence':kind,fps);
  if(kind==='sideGlass')for(const r of rows)for(const p of [r.xyz,r.prev,r.next])p[1]+=2;
  if(kind==='backGlass'||kind==='farFlight'){
   const p=t=>{const d=t-.25;return kind==='backGlass'?[5,19.9675+(d<0?22:-16)*d,1.3+.5*d-4.905*d*d]:[5+1*t,16+3*t,1.5+2*t-4.905*t*t];};
   rows=rows.map(r=>({...r,xyz:p(r.t),prev:p(r.t-.0005),next:p(r.t+.0005)}));
  }
  for(const mask of ['none','one80']){
   const ps=packets(rows,originalConfig,amp,(r,j)=>mask==='one80'&&Math.abs(r.t-.25)<.04&&j%2===0,'ideal');
   cases.push({fps,amp,mask,...compare(rows,ps,kind)});
  }
 }
 const source=[];
 for(const s of JSON.parse(fs.readFileSync(inp)).filter(x=>x.variant==='moderate')){
  const rows=sourceRows(s);source.push({id:s.id,...compare(rows,packets(rows,originalConfig,.5,()=>false,'historical'),'source')});
 }
 const report={cases,source,fullMatchPass:false,confirmedContacts:0,limitations:['Original virtual cameras only; no new camera or resolution.','4px visibility gate unchanged.','Temporal fit assumes one ballistic arc; cannot establish real physical identity.','Source proxy coordinates are not independent ground truth.']};
 fs.writeFileSync(out,JSON.stringify(report,null,2));console.log('TEMPORAL_AB '+JSON.stringify(report));
}
if(require.main===module)main(...process.argv.slice(2));
