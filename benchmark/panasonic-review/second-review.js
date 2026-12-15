'use strict';
// Reproject the existing archive for a per-second visibility audit, not a fresh score replay.
const fs=require('node:fs'),z=require('node:zlib'),rl=require('node:readline');
const {optics,projectFrame}=require('../source_vision/optical_recovery_full');
async function* records(p){for await(const s of rl.createInterface({input:fs.createReadStream(p).pipe(z.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
async function run(archive,players,graphFile,episodesFile,out){
 const data=JSON.parse(fs.readFileSync(episodesFile)),api=optics(),cs=api.makeSwoosh14(.12,25).map(c=>({...c,position:api.V(.015+(c.s===1?.06:0),c.position.y,c.position.z)}));
 const ps=[];for await(const p of records(players))ps.push({t:p.t,readyAt:p.t+.1,valid:p.players.length===4&&p.players.filter(q=>q.side===-1).length===2,players:p.players.map(q=>({xy:q.xy,side:q.side,observed:q.observed,trackletId:q.trackletId}))});
 const seconds=Array.from({length:Math.ceil(data.duration)},(_,t)=>({t,frames:0,source:0,mono:0,stereo:0,other:0,blind:0,late:0,near:0,far:0,playersMin:null,playersMax:null,graph:[],events:[],decisions:[]}));
 let j=-1,n=0;
 for await(const r of records(archive+'/source-and-virtual.jsonl.gz')){
  const t=r.t,s=seconds[Math.floor(t+1e-8)];if(r.frame!==n++||!s)throw Error('clock');s.frames++;
  while(j+1<ps.length&&ps[j+1].t<=t+1e-8)j++;
  const p=r.modes?.['rate-aware']?.source?.p,people=ps[j]??null;
  if(people&&t-people.t<=.65&&people.readyAt<=t+.35){const k=people.players.length;s.playersMin=s.playersMin===null?k:Math.min(k,s.playersMin);s.playersMax=s.playersMax===null?k:Math.max(k,s.playersMax);}
  if(!p)continue;s.source++;
  const rays=projectFrame(api,cs,p.xyz,people,t).qualified,readyAt=Math.max(t+.10,p.readyAt??t);
  if(rays.length&&readyAt>t+.35+1e-8){s.late++;continue;}
  if(!rays.length){s.blind++;continue;}
  if(rays.length===1)s.mono++;else if(rays.length===2&&rays[0].side===rays[1].side)s.stereo++;else s.other++;
  if(rays.some(q=>q.side===-1))s.near++;
  if(rays.some(q=>q.side===1))s.far++;
 }
 if(n!==data.frames)throw Error('frame count');
 const graph=JSON.parse(z.gunzipSync(fs.readFileSync(graphFile)));
 for(const g of graph){const s=seconds[Math.floor(g.t+1e-8)];if(s)s.graph.push({t:g.t,status:g.status,paths:g.paths,accepted:g.accepted,budgetLimited:g.budgetLimited,events:g.alternatives.flatMap(a=>a.events??[]).map(e=>({kind:e.kind??e.type??'unknown',t:e.t??null}))});}
 for(const ep of data.episodes)for(const e of ep.events){
  const summary={id:e.id,t:e.t,readyAt:e.readyAt,kind:e.kind,detected:e.detected,decision:e.decision,why:e.why,lane:e.lane};
  seconds[Math.floor(e.t)].events.push(summary);
  if(seconds[Math.floor(e.readyAt)])seconds[Math.floor(e.readyAt)].decisions.push({id:e.id,kind:e.kind,t:e.t,readyAt:e.readyAt,decision:e.decision});
 }
 // Publish only derived counts and descriptions. Raw ray IDs, 3D geometry,
 // coordinates, player tracks, and original source URLs stay in private repo.
 for(const ep of data.episodes)ep.events=ep.events.map(({raw,linkedEvidence,...e})=>e);
 data.schema='swoosh-panasonic-review-v2';data.seconds=seconds;data.limitations.push('Посекундная оптика рассчитана повторной проекцией архива, граф и решения взяты из сохранённого V5; не новый сквозной прогон.','Стерео здесь означает два доступных луча одной половины, не принятую трекером 3D-позицию.','Точное физическое событие неизвестно, если оно не зафиксировано; отсутствие луча не означает конец очка.');
 fs.writeFileSync(out,JSON.stringify(data));
 console.log(JSON.stringify({frames:n,seconds:seconds.length,episodes:data.episodes.length,signals:seconds.reduce((a,b)=>a+b.events.length,0),graph:seconds.reduce((a,b)=>a+b.graph.length,0),first:seconds.slice(0,5),last:seconds.at(-1),sum:seconds.reduce((a,s)=>{for(const k of ['source','mono','stereo','other','blind','late'])a[k]=(a[k]??0)+s[k];return a;},{})}));
}
run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
