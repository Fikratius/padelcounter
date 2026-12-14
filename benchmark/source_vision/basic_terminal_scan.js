'use strict';
// Reference-blind local ray competition around the full recording's
// pre-existing physical hypotheses. No winner/time annotation read.
const fs=require('node:fs'),zlib=require('node:zlib'),rl=require('node:readline');
const {optics,projectFrame}=require('./optical_recovery_full');
const {scan}=require('./ray_contact_lab');
const {uniqueStereo}=require('../../engine/vision/ray-flight');
async function* records(p){for await(const s of rl.createInterface({input:fs.createReadStream(p).pipe(zlib.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
async function main(archive,players,journal,out){
 const events=JSON.parse(fs.readFileSync(journal)).events.filter(e=>e.kind==='contact_candidate'&&['net_ball','wall','fence','ground'].includes(e.contactKind)).sort((a,b)=>a.t-b.t);
 const seeds=[];for(const e of events)if(!seeds.some(q=>q.contactKind===e.contactKind&&Math.abs(q.t-e.t)<=.25))seeds.push(e);
 const ps=[];for await(const p of records(players))ps.push({...p,valid:p.players.length===4&&p.players.filter(q=>q.side===-1).length===2});
 const at=t=>{let l=0,h=ps.length;while(l<h){const m=(l+h)>>1;if(ps[m].t<t)l=m+1;else h=m;}const p=[ps[l-1],ps[l]].filter(Boolean).sort((a,b)=>Math.abs(a.t-t)-Math.abs(b.t-t))[0];return p&&Math.abs(p.t-t)<=.12?p:{t,players:[]};};
 const api=optics(),cs=api.makeSwoosh14(.12,25).map(c=>({...c,position:api.V(.015+(c.s===1?.06:0),c.position.y,c.position.z)}));
 const rows=[];let frames=0;
 for await(const r of records(archive+'/source-and-virtual.jsonl.gz')){
  if(r.frame!==frames++)throw Error('clock');const p=r.modes?.['rate-aware']?.source?.p;
  if(!p)continue;
  const rs=projectFrame(api,cs,p.xyz,at(r.t),r.t).qualified;
  if(rs.length)rows.push({t:r.t,readyAt:Math.max(r.t+.1,p.readyAt??r.t),rs});
 }
 function range(a,b){let l=0,h=rows.length;while(l<h){const m=(l+h)>>1;if(rows[m].t<a)l=m+1;else h=m;}const o=[];for(let i=l;i<rows.length&&rows[i].t<=b;i++)o.push(rows[i]);return o;}
 const fits=[],scanned=[];
 for(const s of seeds){
  const rr=range(s.t-.5,s.t+.5);
  if(rr.length<10)continue;
  scanned.push(s.t);
  for(const e of scan(rr,at)){
   if(Math.abs(e.t-s.t)>.25||fits.some(q=>Math.abs(q.t-e.t)<.13&&q.kind===e.kind))continue;
   fits.push({...e,readyAt:Math.max(...rr.map(q=>q.readyAt)),seedKind:s.contactKind});
  }
 }
 fits.sort((a,b)=>a.t-b.t);
 const cases=fits.filter(e=>e.kind!=='possible_racket_candidate').map(e=>{
  const rr=range(e.t-2,e.t+1).flatMap(f=>{const q=uniqueStereo(f.rs);return q?[{t:f.t,readyAt:f.readyAt,xyz:q.xyz,sigma:q.sigma}]:[];});
  return {event:e,positions:rr,nearbyFits:fits.filter(q=>q.t>=e.t-2&&q.t<=e.t+1)};
 });
 const r={frames,rayFrames:rows.length,seeds:seeds.length,scanned:scanned.length,fits,cases,scoreEligible:false,limitations:['Offline nominated seed scan from previous MHT; not a new fully causal detection pass.','Projected rays from imperfect source reconstruction. No real device pixels or identity certificate.','No reference labels used.']};
 fs.writeFileSync(out,JSON.stringify(r,null,2));console.log(JSON.stringify({frames,rayFrames:rows.length,seeds:seeds.length,scanned:scanned.length,fits:fits.map(e=>[e.t,e.kind,e.side])}));
}
main(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
