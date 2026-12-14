'use strict';
// Entire clock scanned for optical handoffs. Local contacts and service
// candidates are reported together without inventing match continuity.
const fs=require('node:fs'),zlib=require('node:zlib'),rl=require('node:readline');
const {optics,projectFrame}=require('./optical_recovery_full');
const {scanHandoffs}=require('../../engine/vision/ray-handoff');
const {scan}=require('./ray_contact_lab');
const {uniqueStereo}=require('../../engine/vision/ray-flight');
async function* records(p){for await(const s of rl.createInterface({input:fs.createReadStream(p).pipe(zlib.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
const stamp=t=>[Math.floor(t/3600),Math.floor(t/60)%60,Math.floor(t)%60].map(n=>String(n).padStart(2,'0')).join(':');
async function run(archive,players,serveFile,out){
 const ps=[];for await(const p of records(players))ps.push({...p,valid:p.players.length===4&&p.players.filter(q=>q.side===-1).length===2});
 const cfg=JSON.parse(fs.readFileSync(serveFile)),api=optics(),cs=api.makeSwoosh14(.12,25).map(c=>({...c,position:api.V(.015+(c.s===1?.06:0),c.position.y,c.position.z)}));
 const rows=[],windows=cfg.candidates.filter(e=>e.continuation.status!=='preparation_or_unresolved'&&e.incomingGuard?.status!=='incoming_live_rally_alternative').map(e=>({serve:e,start:e.t-.8,end:e.t+20,rows:[]}));
 let n=0,ix=0,source=0;
 const at=t=>{let l=0,h=ps.length;while(l<h){const m=(l+h)>>1;if(ps[m].t<t)l=m+1;else h=m;}const p=[ps[l-1],ps[l]].filter(Boolean).sort((a,b)=>Math.abs(a.t-t)-Math.abs(b.t-t))[0];return Math.abs(p.t-t)<=.1?p:{t,players:[]};};
 for await(const r of records(archive+'/source-and-virtual.jsonl.gz')){
  if(r.frame!==n++)throw Error('clock');const p=r.modes?.['rate-aware']?.source?.p;
  if(!p)continue;source++;
  const rs=projectFrame(api,cs,p.xyz,at(r.t),r.t).qualified;
  if(rs.length)rows.push({t:r.t,rs});
  for(const w of windows)if(r.t>=w.start&&r.t<=w.end)w.rows.push({t:r.t,rs});
 }
 const strict=scanHandoffs(rows),h=scanHandoffs(rows,{sparse:true});h.events.forEach(e=>e.timecode=stamp(e.t));
 const results=windows.map(({rows:rr,...w})=>{
  const events=scan(rr,at).map(e=>({...e,timecode:stamp(e.t)}));
  const observed=rr.filter(f=>f.rs.length),gaps=observed.slice(1).map((f,i)=>f.t-observed[i].t);
  const links=h.events.filter(e=>e.t>=w.serve.t&&e.t<=w.end);
  return {...w,range:[stamp(w.start),stamp(w.end)],rayFrames:observed.length,stereo:observed.filter(f=>uniqueStereo(f.rs)).length,maxGap:Math.max(0,...gaps),contacts:events,handoffs:links,verifiedServe:false,verifiedTerminal:false,confirmedPoints:0,score:null};
 });
 const report={frames:n,source,rayFrames:rows.length,strictHandoffs:strict,handoffs:h,windows:results,officialScore:null,confirmedPoints:0,scoreEligible:false,limitations:['Automatic candidate windows from previous serve scan; 20s horizon is diagnostic, not inferred rally end.','Original source positions projected to virtual cameras; no actual product pixels or independent ball identity.','Neither handoffs nor contacts certify a legal serve or terminal event.']};
 fs.writeFileSync(out,JSON.stringify(report,null,2));console.log(JSON.stringify({frames:n,source,rayFrames:rows.length,counts:h.counts,events:h.events,windows:results}));
}
run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
