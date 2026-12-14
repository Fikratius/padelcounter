'use strict';
const fs=require('node:fs'),{createIMMFlightTracker}=require('../../engine/vision/imm-flight'),{createRayFlightTracker}=require('../../engine/vision/ray-flight');
const {packets,originalConfig,synthetic,sourceRows}=require('./virtual_four');
const norm=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]));
function evalCase(rows,ps,kind,context=false){
 const result={};
 for(const [name,factory] of [['flight',createRayFlightTracker],['imm',createIMMFlightTracker]]){
  const tr=factory(),out=[];let total=0,accurate=0,post=0,postAccurate=0,mono=0,ambiguity=0;const ids=new Set(),events=[];
  for(let i=0;i<ps.length;i++){
   const f=ps[i],r=rows[i],o=tr.step({...f,...(context&&Math.abs(f.t-.25)<1e-8?{racketContext:{t:f.t,xyz:[5,14,1.4],observed:true}}:{})});out.push(o);
   if(o.confirmed||o.identityCertified)throw Error('unsafe');
   if(o.status==='ambiguous')ambiguity++;
   if(o.eventHypothesis&&o.status!=='coast'&&!events.some(e=>e.kind===o.eventHypothesis.kind&&Math.abs(e.t-o.eventHypothesis.t)<.03))events.push(o.eventHypothesis);
   if(!o.xyz)continue;
   ids.add(o.trackId);mono+=+(o.status==='mono');
   if(!r.xyz)continue;
   total++;const e=norm(o.xyz,r.xyz);accurate+=+(e<=.25);
   if(f.t>.25&&f.t<=.42){post++;postAccurate+=+(e<=.25);}
  }
  result[name]={total,accurate,post,postAccurate,mono,ambiguity,tracks:ids.size,events,matchedHypothesis:events.some(e=>e.kind===kind&&Math.abs(e.t-.25)<=.045),falseHypotheses:events.filter(e=>e.kind!==kind||Math.abs(e.t-.25)>.045).length};
 }
 return result;
}
function racket(fps){
 const pos=t=>{const d=t-.25;return [5+(d<0?1:4)*d,14+(d<0?6:-9)*d,1.4+(d<0?1:4)*d-4.905*d*d];};
 return Array.from({length:Math.floor(.5*fps)+1},(_,i)=>{const t=i/fps;return {t,xyz:pos(t),prev:pos(t-.0005),next:pos(t+.0005),people:[]};});
}
function main(inp,out){
 const cases=[];
 for(const fps of [60,120])for(const amp of [.5,1.5])for(const kind of ['floor','wall_or_fence','net','flythrough','racket'])for(const mask of ['none','one80','both80']){
  const rows=kind==='racket'?racket(fps):synthetic(kind,fps);
  // Put the side-wall bounce in the glass end zone, not the mesh zone.
  if(kind==='wall_or_fence')for(const r of rows)for(const p of [r.xyz,r.prev,r.next])p[1]+=2;
  const ps=packets(rows,originalConfig,amp,(r,j)=>Math.abs(r.t-.25)<.04&&(mask==='both80'||mask==='one80'&&j%2===0),'ideal');
  cases.push({fps,amp,kind,mask,frames:rows.length,...evalCase(rows,ps,kind==='wall_or_fence'?'glass':kind,kind==='racket')});
 }
 const source=[];
 for(const s of JSON.parse(fs.readFileSync(inp)).filter(x=>x.variant==='moderate')){
  const rows=sourceRows(s),ps=packets(rows,originalConfig,.5,()=>false,'historical');
  source.push({id:s.id,frames:rows.length,...evalCase(rows,ps,null)});
 }
 const report={cases,source,fullMatchPass:false,confirmedContacts:0,limitations:['Original virtual B0224 geometry only.','Racket context supplied by synthetic fixture only; real racket evidence unavailable.','Events are competing model hypotheses, not confirmed contacts.','Source positions are not independent ground truth.']};
 fs.writeFileSync(out,JSON.stringify(report,null,2));console.log('IMM_AB '+JSON.stringify(report));
}
if(require.main===module)main(...process.argv.slice(2));
