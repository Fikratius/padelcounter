'use strict';
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),readline=require('node:readline');
const {optics,projectFrame}=require('./optical_recovery_full');
const {fitDeparture}=require('./serve_ray_departure');
const inv=require('./reference_inventory.json');
async function* records(p){for await(const s of readline.createInterface({input:fs.createReadStream(p).pipe(zlib.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
const inc=(c,k)=>c[k]=(c[k]??0)+1;
async function run(archive,players,out){
 const api=optics(),cs=api.makeSwoosh14(.12,25);
 const people=[];for await(const r of records(path.join(players,'panasonic-players.jsonl.gz')))people.push({...r,valid:r.players.length===4&&r.players.filter(p=>p.side===-1).length===2});
 const nearest=t=>{let l=0,h=people.length;while(l<h){const m=(l+h)>>1;if(people[m].t<t)l=m+1;else h=m;}return [people[l-1],people[l]].filter(Boolean).sort((a,b)=>Math.abs(a.t-t)-Math.abs(b.t-t))[0];};
 const rows=[];let frames=0;
 for await(const row of records(path.join(archive,'source-and-virtual.jsonl.gz'))){
  if(row.frame!==frames++)throw Error('frame gap');
  const t=row.t,obs=nearest(t);
  if(Math.abs(obs.t-t)>.12)continue;
  const p=row.modes?.['rate-aware']?.source?.p;
  if(!p)continue;
  const rays=projectFrame(api,cs,p.xyz,obs,t).qualified;
  if(rays.length)rows.push({t,rays,readyAt:Math.max(t+.55,p.readyAt??t)});
 }
 const statuses={},events=[];
 for(let i=3;i<rows.length-4;i++){
  const t=rows[i].t,lo=rows[i-1].t;
  if(t-lo<.025||t-lo>.45)continue;
  const pre=rows.slice(Math.max(0,i-12),i).filter(r=>lo-r.t<=.18);
  const post=rows.slice(i,i+13).filter(r=>r.t-t<=.24);
  const obs=nearest(lo);
  // Only test at genuinely dense player intervals.
  if(Math.abs(obs.t-lo)>.12)continue;
  for(const n of [post.length,Math.min(8,post.length),Math.min(5,post.length)]){
   if(n<5)continue;
   const q=fitDeparture(post.slice(0,n),pre,obs);inc(statuses,q.status);
   if(q.status==='conditional_departure'){
    if(!events.length||q.interval[0]-events.at(-1).interval[0]>.55)events.push(q);
    break;
   }
  }
 }
 const nearby=events.map(e=>({interval:e.interval,nearAuthorStarts:inv.rows.filter(r=>r.start>=e.interval[0]-1.2&&r.start<=e.interval[1]+1.2).map(r=>r.id)}));
 const report={frames,rayRows:rows.length,statuses,events,nearby,confirmed:false,scoreEligible:false,limitations:['Virtual rays projected from archived uncertain source tracks, no product pixels.','Reference start times only used after inference.','No complete independent serve truth.']};
 fs.writeFileSync(out,JSON.stringify(report,null,2));console.log(JSON.stringify({frames,rayRows:rows.length,statuses,nearby}));
}
run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
