'use strict';
// Keep original source reconstruction separate from candidate optical geometry.
// Real archived pairs used only to project simulated bearings, not as judge facts.
const fs=require('node:fs'),zlib=require('node:zlib'),rl=require('node:readline');
const {base,cameras,rays,stereo}=require('./optics_parameter_lab');
const {scan,monoFit}=require('./ray_contact_lab');
async function* records(p){for await(const s of rl.createInterface({input:fs.createReadStream(p).pipe(zlib.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
const stamp=t=>[Math.floor(t/3600),Math.floor(t/60)%60,Math.floor(t)%60].map(x=>String(x).padStart(2,'0')).join(':');
async function run(archive,players,sweep,out){
 const s=JSON.parse(fs.readFileSync(sweep)),cfgs={base,face:{...base,face:.045},relaxed:s.relaxed[0].cfg};
 const people=[];for await(const r of records(players))people.push(r);
 const at=t=>{let lo=0,hi=people.length;while(lo<hi){const m=(lo+hi)>>1;if(people[m].t<t)lo=m+1;else hi=m;}const q=[people[lo-1],people[lo]].filter(Boolean).sort((a,b)=>Math.abs(a.t-t)-Math.abs(b.t-t))[0];return Math.abs(q.t-t)<=.10+1e-8?q:{t,players:[]};};
 const windows=[{id:2,start:34,end:39},{id:10,start:154,end:160},{id:12,start:193,end:199},{id:20,start:353,end:360},{id:22,start:390,end:397},{id:36,start:674,end:681},{id:52,start:1017,end:1024},{id:43,start:2622,end:2627},{id:61,start:3669,end:3674}];
 const lanes=Object.fromEntries(Object.entries(cfgs).map(([k,cfg])=>[k,{cfg,cs:cameras(cfg),counts:{source:0,any:0,mono:0,stereo:0,nearSource:0,nearAny:0,nearStereo:0},windows:windows.map(w=>({...w,rows:[]}))}]));
 let frames=0;
 for await(const row of records(archive+'/source-and-virtual.jsonl.gz')){
  if(row.frame!==frames++)throw Error('clock');
  const p=row.modes?.['rate-aware']?.source?.p,t=row.t;if(!p)continue;
  const ps=at(t).players;
  for(const l of Object.values(lanes)){
   const rs=rays(l.cs,p.xyz,ps,l.cfg),q=stereo(rs),c=l.counts;
   c.source++;c.any+=+!!rs.length;c.mono+=+(rs.length===1);c.stereo+=+!!q;
   if(Math.abs(p.xyz[1]-10)<1){c.nearSource++;c.nearAny+=+!!rs.length;c.nearStereo+=+!!q;}
   for(const w of l.windows)if(t>=w.start&&t<=w.end)w.rows.push({t,rs,proxy:p.xyz});
  }
 }
 for(const [name,l] of Object.entries(lanes)){
  delete l.cs;
  l.windows=l.windows.map(({rows,...w})=>{
   const events=scan(rows,at),mono=monoFit(rows);
   return {...w,range:[stamp(w.start),stamp(w.end)],source:rows.length,any:rows.filter(q=>q.rs.length).length,stereo:rows.filter(q=>stereo(q.rs)).length,events:events.map(e=>({...e,timecode:stamp(e.t)})),mono:mono.length,monoProxyWithin25cm:mono.filter(m=>Math.hypot(...m.xyz.map((x,j)=>x-rows.find(q=>q.t===m.t).proxy[j]))<=.25).length};
  });
  console.log(name,JSON.stringify(l.counts),l.windows.map(w=>[w.id,w.events.map(e=>[e.kind,e.timecode]),w.mono]));
 }
 fs.writeFileSync(out,JSON.stringify({frames,lanes,scoreEligible:false,officialScore:null,limitations:['Only available reconstructed source pairs; no new underlying video detections.','Contact scan is on nominated windows, not full match scoring.','Player boxes are original source proposals.','Simulated alternate geometry not physical hardware; unknown occlusion remains unknown.','No independent real contact or winner certificate.']},null,2));
}
run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
