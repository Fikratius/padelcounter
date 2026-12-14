'use strict';
const fs=require('node:fs'),zlib=require('node:zlib'),rl=require('node:readline');
const {createPointEnding}=require('../../engine/integration/point-ending');
const {createTerminalBounceCues}=require('../../engine/vision/terminal-bounce-cues');
const {optics,projectFrame}=require('./optical_recovery_full');
async function* records(p){for await(const s of rl.createInterface({input:fs.createReadStream(p).pipe(zlib.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
async function run(archive,players,out){
 const api=optics(),cs=api.makeSwoosh14(.12,25).map(c=>({...c,position:api.V(.015+(c.s===1?.06:0),c.position.y,c.position.z)})),ids={'П1':'1:0','П2':'1:1','Л1':'-1:0','Л2':'-1:1'},ps=[];
 for await(const p of records(players))ps.push({t:p.t,readyAt:p.t+.1,valid:p.players.length===4&&p.players.filter(q=>q.side===-1).length===2,players:p.players.map(q=>({xy:q.xy,side:q.side,trackletId:q.trackletId,observed:q.observed}))});
 const physics=createTerminalBounceCues(),strict=createPointEnding(),s=createPointEnding({quietSpeed:1.2,quietDuration:.4,motionTimeout:.35,maxMotionAge:3,minPlayers:2,minQuietSamples:2,activityAge:4});let n=0,j=-1;
 for await(const r of records(archive+'/source-and-virtual.jsonl.gz')){
  const t=r.t,readyAt=t+.35;
  while(j+1<ps.length&&ps[j+1].t<=t+1e-8)j++;
  const p=r.modes?.['rate-aware']?.source?.p,pa=p?Math.max(t+.1,p.readyAt??t):t,people=ps[j]??null;
  const candidates=p&&pa<=readyAt+1e-8?projectFrame(api,cs,p.xyz,people,t).qualified.map(q=>({...q,camera:ids[q.camera],readyAt:pa})):[];
  const frame={t,readyAt,players:people,candidates};strict.push(frame);s.push(frame);physics.push(frame);n++;
 }
 const q=s.report(),base=strict.report();fs.writeFileSync(out,JSON.stringify({frames:n,strict:base,relaxed:q,physics:physics.report(),limitations:['Virtual bearings, offline player detector and assumed availability.','Behavioral candidates not confirmed boundaries or points.','No reference loaded during inference.']},null,2));console.log(JSON.stringify({frames:n,strict:base.counts,relaxed:q.counts,physics:physics.report().counts}));
}
run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
