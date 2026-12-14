'use strict';
// Each source association is a competing simulated optical journal.
// No candidate source XYZ is supplied to the global ray optimizer.
const fs=require('node:fs'),zlib=require('node:zlib'),rl=require('node:readline');
const {optics,projectFrame}=require('./optical_recovery_full');
const {camerasForMount,profile}=require('../../engine/vision/observability');
const {uniqueStereo}=require('../../engine/vision/ray-flight');
const {reconstruct,collect}=require('../../engine/vision/event-history');
const {optimize}=require('../../engine/vision/rally-global');
const {scan}=require('./ray_contact_lab');
const {scanHandoffs}=require('../../engine/vision/ray-handoff');
async function* records(p){for await(const s of rl.createInterface({input:fs.createReadStream(p).pipe(zlib.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
const stamp=t=>[Math.floor(t/3600),Math.floor(t/60)%60,Math.floor(t)%60].map(n=>String(n).padStart(2,'0')).join(':');
function fit(rows,people,rig,readyAt,mountSide){
 if(rows.length<6)return {status:'insufficient_support',samples:rows.length};
 const a=rows[0].t,b=rows.at(-1).t;
 if(b-a<.06)return {status:'insufficient_duration'};
 const ctx=people.filter(p=>p.t>=a-.03&&p.t<=b+.03).flatMap(p=>p.players.map(q=>({t:p.t,readyAt:p.t,xyz:[...q.xy,0],side:q.side,observed:true,sigma:.2,playerId:String(q.trackletId),sideCoverageComplete:false})));
 const at=t=>{let l=0,h=people.length;while(l<h){const m=(l+h)>>1;if(people[m].t<t)l=m+1;else h=m;}const p=[people[l-1],people[l]].filter(Boolean).sort((a,b)=>Math.abs(a.t-t)-Math.abs(b.t-t))[0];return p&&Math.abs(p.t-t)<=.12?p:{t,players:[]};};
 const rays=rows.map(f=>({t:f.t,rs:f.rayEvidence}));
 const local=scan(rays,at).map(e=>({...e,readyAt,source:'glass_fit'}));
 const hand=scanHandoffs(rays,{sparse:true}).events.filter(e=>e.status==='conditional_clear_crossing').map(e=>({...e,kind:'cross_net',readyAt,source:'primary_geometry'}));
 const input=[...collect({rows}),...local,...hand];
 const history=reconstruct(input,{asOf:readyAt,offline:true,beam:32,maxGroups:160});
 const q=optimize({history,rows,cameras:rig.map(c=>({id:c.id,s:c.side,position:c.o,forward:c.f,right:c.r})),calibration:profile,playerContext:ctx},{mountSide,asOf:readyAt,maxDuration:30,maxKnots:20,maxSamples:5000,maxHistories:32});
 return {status:q.status,samples:q.samples??0,candidates:q.candidates??0,accepted:q.accepted??0,plausibleOutcomes:q.plausibleOutcomes??[],historyStatus:history.status,localEvents:local.map(e=>({kind:e.kind,t:e.t,timecode:stamp(e.t),side:e.side,xyz:e.xyz})),handoffs:hand.length,leading:q.hypotheses?.slice(0,4).map(h=>({cost:h.cost,events:h.events,conditionalWinner:h.conditionalWinner,components:h.components,trajectory:h.trajectory}))??[],scoreEligible:false};
}
async function main(graph,players,out){
 const g=JSON.parse(fs.readFileSync(graph)),people=[];for await(const r of records(players))people.push({...r,valid:r.players.length===4&&r.players.filter(p=>p.side===-1).length===2});
 const mountSide=1,rig=camerasForMount(mountSide),api=optics(),cs=api.makeSwoosh14(.12,25).map(c=>({...c,position:api.V(.015+(c.s===1?.06:0),c.position.y,c.position.z)}));
 const ids={'П1':'1:0','П2':'1:1','Л1':'-1:0','Л2':'-1:1'};
 const outRows=[];
 for(const w of g.windows){
  const pp=people.filter(p=>p.t>=w.start-.2&&p.t<=w.end+.2),results=[],seen=new Set();
  for(const [name,v] of Object.entries(w.variants))for(const [rank,h] of v.histories.slice(0,4).entries()){
   const key=h.path.map(p=>p.frame+':'+p.rawIndices.join(',')).join('/');
   if(seen.has(key))continue;seen.add(key);
   const readyAt=Math.max(w.end,...h.path.map(p=>p.readyAt)),rows=[],parts=[];let current=[];
   for(const p of h.path){
    if(p.transition==='restart'&&current.length){parts.push(current);current=[];}
    const t=p.frame/50,obs=pp.reduce((a,b)=>Math.abs(a.t-t)<=Math.abs(b.t-t)?a:b,{t:-1e9,players:[],valid:false});
    const rs=projectFrame(api,cs,p.xyz,obs,t).qualified.map(r=>({...r,camera:ids[r.camera],readyAt}));
    const row={t,readyAt,rayEvidence:rs};rows.push(row);current.push(row);
   }
   if(current.length)parts.push(current);
   const observed=rows.filter(f=>f.rayEvidence.length);
   const whole=fit(observed,pp,rig,readyAt,mountSide);
   const fragments=parts.map(p=>p.filter(f=>f.rayEvidence.length)).filter(p=>p.length>=6&&p.at(-1).t-p[0].t>=.06).map(p=>({start:p[0].t,end:p.at(-1).t,...fit(p,pp,rig,readyAt,mountSide)}));
   results.push({name,rank,sourcePairs:h.path.length,rayFrames:observed.length,stereo:observed.filter(f=>uniqueStereo(f.rayEvidence)).length,mono:observed.filter(f=>f.rayEvidence.length===1).length,cameras:[...new Set(observed.flatMap(f=>f.rayEvidence.map(r=>r.camera)))],restarts:parts.length,whole,fragments});
  }
  const summary={id:w.id,range:[stamp(w.start),stamp(Math.ceil(w.end))],histories:results.length,whole:results.map(r=>r.whole.status),fragments:results.reduce((a,r)=>a+r.fragments.length,0),fitFragments:results.reduce((a,r)=>a+r.fragments.filter(q=>['ambiguous','conditional_fit'].includes(q.status)).length,0),localContacts:results.reduce((a,r)=>a+r.whole.localEvents?.length,0)};
  console.log(JSON.stringify(summary));outRows.push({...summary,results});
 }
 fs.writeFileSync(out,JSON.stringify({windows:outRows,scoreEligible:false,officialScore:null,limitations:['Only top four paths per beam, shared underlying evidence.','Projected rays from candidate source pairs, not real device pixels or actual independent monocular candidate banks.','No independent 3D racket measurements; player context only.','Whole fit includes unresolved restarts, so rejected fit or partial fit never closes point.','Offline future data allowed, no real-time latency claim.']}));
}
main(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
