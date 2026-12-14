'use strict';
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),readline=require('node:readline');
const {optics,projectFrame}=require('./optical_recovery_full');
const {createIMMFlightTracker}=require('../../engine/vision/imm-flight');
const {smoothFixedLag}=require('../../engine/vision/fixed-lag');
const {fitMono}=require('./mono_gravity_audit');
const {uniqueStereo}=require('../../engine/vision/ray-flight');
const inv=require('./reference_inventory.json');
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
async function* records(p){for await(const s of readline.createInterface({input:fs.createReadStream(p).pipe(zlib.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
const inc=(c,k)=>c[k]=(c[k]??0)+1;
function analyze(rows){
 const variants={base:{},temporal:{temporal:true},age:{temporal:true,depthAgeOnly:true},mixture:{temporal:true,depthMixture:true,observability:true}};
 const tracks=Object.fromEntries(Object.entries(variants).map(([k,v])=>[k,createIMMFlightTracker(v)]));
 const stats={frames:rows.length,mono:0,stereo:0,strongStereo:0,blind:0,variants:{},gravity:{short:{},long:{}},lag:{}};
 const recent=[];
 for(const [k] of Object.entries(tracks))stats.variants[k]={};
 for(const f of rows){
  const n=f.rayEvidence.length;inc(stats,n===0?'blind':n===1?'mono':'stereo');if(uniqueStereo(f.rayEvidence))stats.strongStereo++;
  recent.push(f);while(recent.length&&f.t-recent[0].t>.50+1e-8)recent.shift();
  for(const [k,tr] of Object.entries(tracks)){
   const r=tr.step(f),s=stats.variants[k];
   if(r.confirmed||r.identityCertified)throw Error('unsafe');
   if(n===1){
    if(r.hypotheses.length)inc(s,'monoRetained');
    if(r.xyz&&r.rayObserved){inc(s,'monoPosition');if(f.proxy&&Math.hypot(...r.xyz.map((x,i)=>x-f.proxy[i]))<=.25)inc(s,'proxyWithin25cm');else inc(s,'proxyOutside25cm');}
    if(r.depthAmbiguous)inc(s,'depthAmbiguous');
   }
   if(n===2&&r.observed)inc(s,'stereoPosition');
  }
  if(n===1){
   for(const [k,span] of [['short',.30],['long',.50]]){
    const r=fitMono(recent,{span});inc(stats.gravity[k],r.status);
    if(r.xyz){if(f.proxy&&Math.hypot(...r.xyz.map((x,i)=>x-f.proxy[i]))<=.25)inc(stats.gravity[k],'proxyWithin25cm');else inc(stats.gravity[k],'proxyOutside25cm');}
   }
  }
 }
 const lag=smoothFixedLag(rows);stats.lag={windows:lag.windows.length,positions:lag.positions.length,contacts:lag.contacts.length,status:lag.status};
 return stats;
}
async function run(archive,players,out){
 const manifest=read(path.join(archive,'source-manifest.json')),api=optics(),cs=api.makeSwoosh14(.12,25);
 const people=[];for await(const r of records(path.join(players,'panasonic-players.jsonl.gz')))people.push({...r,valid:r.players.length===4&&r.players.filter(p=>p.side===-1).length===2});
 // Historical interval boundaries nominate windows; reference winners not used.
 const windows=inv.rows.map(r=>({id:r.id,start:Math.max(0,(r.outcome?.terminalTime??r.end)-2),end:(r.outcome?.terminalTime??r.end)+1,rows:[]}));
 let index=0,frames=0;
 for await(const row of records(path.join(archive,'source-and-virtual.jsonl.gz'))){
  if(row.frame!==frames++)throw Error('frame gap');
  const t=row.t,ws=windows.filter(w=>t>=w.start&&t<=w.end);if(!ws.length)continue;
  while(index+1<people.length&&Math.abs(people[index+1].t-t)<=Math.abs(people[index].t-t))index++;
  const p=row.modes?.['rate-aware']?.source?.p;
  const rs=p?projectFrame(api,cs,p.xyz,people[index],t).qualified:[];
  const f={t,readyAt:Math.max(t+.25+(manifest.sourceDelay??0),p?.readyAt??t),rayEvidence:rs,proxy:p?.xyz??null};
  for(const w of ws)w.rows.push(f);
 }
 if(frames!==manifest.frames)throw Error('incomplete');
 const results=windows.map(({rows,...w})=>({...w,...analyze(rows)}));
 const totals={};function add(dst,src){for(const [k,v] of Object.entries(src))if(typeof v==='number')dst[k]=(dst[k]??0)+v;else if(v&&typeof v==='object')add(dst[k]??={},v);}
 for(const r of results){const {id,start,end,...q}=r;add(totals,q);}
 fs.writeFileSync(out,JSON.stringify({frames,totals,windows:results,scoreEligible:false,limitations:['Targeted windows, not a match-wide tracker replay.','Proxy XYZ generated the virtual rays: agreement is circular, not independent accuracy.','IMM variants evaluated in capture order offline; actual availability checked only by fixed-lag module.','No verified contacts or score.']},null,2));
 console.log(JSON.stringify({frames,totals},null,2));for(const q of results.filter(r=>[10,20,36,52].includes(r.id)))console.log(JSON.stringify(q));
}
if(require.main===module)run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
module.exports={analyze};
