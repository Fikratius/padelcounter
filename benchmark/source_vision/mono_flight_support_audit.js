'use strict';
// Causal-clock survey of single-bearing free flight. No reference time
// or winner enters fitting. Source XYZ only used for nominal projection
// and retrospective consistency comparison, not for estimating depth.
const fs=require('node:fs'),z=require('node:zlib'),rl=require('node:readline');
const {optics,projectFrame}=require('./optical_recovery_full');
const {createMonoFlightSupport}=require('../../engine/vision/mono-flight-support');
async function* records(p){for await(const s of rl.createInterface({input:fs.createReadStream(p).pipe(z.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
async function run(archive,players,out){
 const api=optics(),cs=api.makeSwoosh14(.12,25).map(c=>({...c,position:api.V(.015+(c.s===1?.06:0),c.position.y,c.position.z)}));
 const ids={'П1':'1:0','П2':'1:1','Л1':'-1:0','Л2':'-1:1'},ps=[];
 for await(const p of records(players))ps.push({...p,valid:p.players.length===4&&p.players.filter(q=>q.side===-1).length===2});
 const tracker=createMonoFlightSupport(),checks=[],source=new Map();let n=0,j=-1;
 for await(const r of records(archive+'/source-and-virtual.jsonl.gz')){
  const t=r.t,readyAt=t+.35;
  if(r.frame!==n++)throw Error('clock');
  while(j+1<ps.length&&ps[j+1].t<=t+1e-8)j++;
  const p=r.modes?.['rate-aware']?.source?.p;
  const avail=p?Math.max(t+.1,p.readyAt??t):t;
  if(p)source.set(r.frame,p.xyz);
  source.delete(r.frame-60);
  const candidates=p&&avail<=readyAt+1e-8?projectFrame(api,cs,p.xyz,ps[j]??null,t).qualified.map(q=>({...q,camera:ids[q.camera],observationId:r.frame+'/'+ids[q.camera],readyAt:avail})):[];
  const q=tracker.push({t,readyAt,candidates});
  if(q){
   const f=source.get(Math.round(q.start*50)),l=source.get(r.frame),dist=(a,b)=>a&&b?Math.hypot(...a.map((v,i)=>v-b[i])):null;
   checks.push({t:q.t,start:q.start,firstErrorAgainstProjectionSource:dist(f,q.first),lastErrorAgainstProjectionSource:dist(l,q.last),sigma:q.sigma});
  }
 }
 const r=tracker.report(),good=checks.filter(q=>Math.max(q.firstErrorAgainstProjectionSource??Infinity,q.lastErrorAgainstProjectionSource??Infinity)<=.35);
 const summary={frames:n,counts:r.counts,endpointAgreement35cm:good.length,checked:checks.length,events:r.events,checks,scoreEligible:false,limitations:['Projection source is not independent truth.','No actual camera imagery.','Model-only depth not admitted to the score.','No reference winners used.']};
 fs.writeFileSync(out,JSON.stringify(summary,null,2));console.log(JSON.stringify({frames:n,counts:r.counts,endpointAgreement35cm:good.length,checked:checks.length,focus:r.events.filter(q=>q.t>=355.4&&q.t<=357.7)}));
}
run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
