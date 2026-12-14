'use strict';
const fs=require('node:fs'),zlib=require('node:zlib'),rl=require('node:readline');
const {createLiveServeCues}=require('../../engine/integration/live-serve-cues');
const {optics,projectFrame}=require('./optical_recovery_full');
async function* records(p){for await(const s of rl.createInterface({input:fs.createReadStream(p).pipe(zlib.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
async function run(archive,players,out){
 const api=optics(),cs=api.makeSwoosh14(.12,25).map(c=>({...c,position:api.V(.015+(c.s===1?.06:0),c.position.y,c.position.z)})),ids={'П1':'1:0','П2':'1:1','Л1':'-1:0','Л2':'-1:1'},ps=[];
 for await(const p of records(players))ps.push({t:p.t,readyAt:p.t+.1,valid:p.players.length===4&&p.players.filter(q=>q.side===-1).length===2,players:p.players.map(q=>({xy:q.xy,side:q.side,trackletId:q.trackletId}))});
 const s=createLiveServeCues();let n=0,j=-1;
 for await(const r of records(archive+'/source-and-virtual.jsonl.gz')){
  const t=r.t,readyAt=t+.35;
  while(j+1<ps.length&&ps[j+1].t<=t+1e-8)j++;
  const p=r.modes?.['rate-aware']?.source?.p,pa=p?Math.max(t+.1,p.readyAt??t):t,people=ps[j]??null;
  const candidates=p&&pa<=readyAt+1e-8?projectFrame(api,cs,p.xyz,people,t).qualified.map(q=>({...q,camera:ids[q.camera],readyAt:pa})):[];
  s.push({t,readyAt,players:people,candidates});n++;
 }
 const q=s.report();fs.writeFileSync(out,JSON.stringify({frames:n,...q,limitations:['Assumed source/player delivery and virtual bearings, not hardware.','Departure cue not legal service, identity or score.']},null,2));console.log(JSON.stringify({frames:n,counts:q.counts,events:q.events}));
}
run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
