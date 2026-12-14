'use strict';
// Separate retrospective visibility audit; does not inject labels into the live score.
const fs=require('node:fs'),zlib=require('node:zlib'),rl=require('node:readline');
const {optics,projectFrame}=require('./optical_recovery_full');
const {fitMonoNetDrop}=require('../../engine/vision/mono-net-drop');
async function* records(p){for await(const s of rl.createInterface({input:fs.createReadStream(p).pipe(zlib.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
async function main(archive,players,journal,reference,out){
 const api=optics(),cs=api.makeSwoosh14(.12,25).map(c=>({...c,position:api.V(.015+(c.s===1?.06:0),c.position.y,c.position.z)}));
 const ps=[];for await(const p of records(players))ps.push({...p,valid:p.players.length===4&&p.players.filter(q=>q.side===-1).length===2});
 const rows=[];let n=0,j=-1;
 for await(const r of records(archive+'/source-and-virtual.jsonl.gz')){
  const t=r.t;if(n++!==r.frame)throw Error('clock');
  while(j+1<ps.length&&ps[j+1].t<=t+1e-8)j++;
  const p=r.modes?.['rate-aware']?.source?.p;
  if(!p)continue;
  const rs=projectFrame(api,cs,p.xyz,ps[j]??null,t).qualified.map(q=>({...q,observationId:r.frame+'/'+q.camera}));
  rows.push({t,readyAt:Math.max(t+.1,p.readyAt??t),rs});
 }
 const seeds=[];
 for(const e of JSON.parse(fs.readFileSync(journal)).events.filter(e=>e.contactKind==='net_ball').sort((a,b)=>a.t-b.t))if(!seeds.some(q=>Math.abs(q-e.t)<.25))seeds.push(e.t);
 function window(t){
  const rr=rows.filter(q=>Math.abs(q.t-t)<=.75),rays=rr.filter(q=>q.rs.length);
  return {seed:t,sourceFrames:rr.length,rayFrames:rays.length,mono:rays.filter(q=>q.rs.length===1).length,stereo:rays.filter(q=>q.rs.length===2).length,...fitMonoNetDrop(rays)};
 }
 const blind=seeds.map(window);
 const focused=JSON.parse(fs.readFileSync(reference)).rows.filter(q=>q.outcome&&[2,12,20,52].includes(q.id)).map(q=>({id:q.id,referenceWinner:q.outcome.winnerSide,referenceSeeded:true,...window(q.outcome.terminalTime)}));
 const r={frames:n,seedCount:seeds.length,blind,focused,scoreEligible:false,limitations:['Retrospective prior MHT seeds and separate reference-seeded diagnostic.','Source xyz used only for simulation, not as measured SWOOSH input.','Not a live score or physical camera test.']};
 fs.writeFileSync(out,JSON.stringify(r,null,2));console.log(JSON.stringify({frames:n,seedCount:seeds.length,blindFits:blind.flatMap(q=>q.hypotheses),focused}));
}
main(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
