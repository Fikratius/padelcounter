'use strict';
// Counterfactual visibility bound. Below-threshold projections are not
// evidence of real pixel detection and cannot be used to certify a point.
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),readline=require('node:readline');
const {optics,projectFrame}=require('./optical_recovery_full');
const {createIMMFlightTracker}=require('../../engine/vision/imm-flight');
const {uniqueStereo}=require('../../engine/vision/ray-flight');
const {fitAcross}=require('./multi_ray_bootstrap_audit');
async function* records(p){for await(const s of readline.createInterface({input:fs.createReadStream(p).pipe(zlib.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
const inc=(c,k,n=1)=>c[k]=(c[k]??0)+n;
async function run(archive,players,out){
 const api=optics(),cs=api.makeSwoosh14(.12,25);
 const people=[];for await(const r of records(path.join(players,'panasonic-players.jsonl.gz')))people.push({...r,valid:r.players.length===4&&r.players.filter(p=>p.side===-1).length===2});
 const windows=[{id:10,start:155.2,end:158.5},{id:20,start:354.64,end:357.9},{id:36,start:675.345,end:678.345},{id:52,start:1018.915,end:1021.915}].map(w=>({...w,rows:[],reason:{}}));
 let index=0,frames=0;
 for await(const row of records(path.join(archive,'source-and-virtual.jsonl.gz'))){
  if(row.frame!==frames++)throw Error('frame gap');
  const t=row.t,ws=windows.filter(w=>t>=w.start&&t<=w.end);if(!ws.length)continue;
  while(index+1<people.length&&Math.abs(people[index+1].t-t)<=Math.abs(people[index].t-t))index++;
  const p=row.modes?.['rate-aware']?.source?.p;
  const q=p?projectFrame(api,cs,p.xyz,people[index],t):null;
  for(const w of ws){
   for(const [k,n] of Object.entries(q?.reason??{}))inc(w.reason,k,n);
   w.rows.push({t,source:!!p,proxy:p?.xyz??null,qualified:q?.qualified??[],partial:q?.partial??[],ideal:q?.ideal??[]});
  }
 }
 const results=windows.map(({rows,...w})=>{
  const variants={};
  for(const k of ['qualified','partial','ideal']){
   const tr=createIMMFlightTracker({temporal:true,depthMixture:true,observability:true});
   const c={source:0,mono:0,stereo:0,blind:0,usableStereo:0,monoRetained:0,monoPosition:0,stereoPosition:0};
   const recent=[];c.bootstrap={};
   for(const f of rows){
    c.source+=+f.source;const rs=f[k],n=rs.length;c[n===0?'blind':n===1?'mono':'stereo']++;
    c.usableStereo+=+!!uniqueStereo(rs);
    recent.push({t:f.t,rayEvidence:rs});while(recent.length&&f.t-recent[0].t>.50+1e-8)recent.shift();
    if(rs.length&&!uniqueStereo(rs)){
     const q=fitAcross(recent);inc(c.bootstrap,q.status);
     if(q.xyz){inc(c.bootstrap,Math.hypot(...q.xyz.map((x,i)=>x-f.proxy[i]))<=.25?'proxyWithin25cm':'proxyOutside25cm');}
    }
    const r=tr.step({t:f.t,rayEvidence:rs});
    if(r.confirmed||r.identityCertified)throw Error('unsafe');
    if(n===1){c.monoRetained+=+!!r.hypotheses.length;c.monoPosition+=+!!(r.xyz&&r.rayObserved);}
    c.stereoPosition+=+!!r.observed;
   }
   variants[k]=c;
  }
  return {...w,variants};
 });
 fs.writeFileSync(out,JSON.stringify({frames,results,scoreEligible:false,limitations:['Partial includes below-size or occlusion-quality threshold, ideal removes known-player occlusions. These are geometric upper bounds, not recovered sensor observations.','No camera geometry or scoring thresholds changed.']},null,2));console.log(JSON.stringify(results,null,2));
}
run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
