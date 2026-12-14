'use strict';
// Reference-blind full-clock candidate scan and separately labelled
// focused diagnostics. No manual result enters a fit or a scoreboard.
const fs=require('node:fs'),zlib=require('node:zlib'),rl=require('node:readline');
const {optics,projectFrame}=require('./optical_recovery_full');
const {fitNetEnding}=require('../../engine/vision/net-ending-fit');
const {createRallySegmentation}=require('../../engine/integration/rally-segmentation');
const {createLiveServeCues}=require('../../engine/integration/live-serve-cues');
const {createPointEnding}=require('../../engine/integration/point-ending');
const {createTerminalBounceCues}=require('../../engine/vision/terminal-bounce-cues');
async function* records(p){for await(const s of rl.createInterface({input:fs.createReadStream(p).pipe(zlib.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
async function main(archive,players,journal,reference,out){
 const api=optics(),cs=api.makeSwoosh14(.12,25).map(c=>({...c,position:api.V(.015+(c.s===1?.06:0),c.position.y,c.position.z)})),ids={'П1':'1:0','П2':'1:1','Л1':'-1:0','Л2':'-1:1'};
 const ps=[];for await(const p of records(players))ps.push({t:p.t,readyAt:p.t+.1,valid:p.players.length===4&&p.players.filter(q=>q.side===-1).length===2,players:p.players.map(q=>({xy:q.xy,side:q.side,trackletId:q.trackletId,observed:q.observed}))});
 const cadence={samples:ps.length,gaps:ps.length-1,over350ms:0,around500ms:0,over650ms:0};
 for(let i=1;i<ps.length;i++){const dt=ps[i].t-ps[i-1].t;cadence.over350ms+=+(dt>.35+1e-8);cadence.around500ms+=+(Math.abs(dt-.5)<1e-8);cadence.over650ms+=+(dt>.65+1e-8);}
 const segments=[.35,.65].map(playerMaxGap=>createRallySegmentation({playerMaxGap})),serve=createLiveServeCues(),ending=createPointEnding({mode:'proposal'}),bounce=createTerminalBounceCues();
 const rows=[];let n=0,j=-1;
 for await(const r of records(archive+'/source-and-virtual.jsonl.gz')){
  const t=r.t,readyAt=t+.35;if(n++!==r.frame)throw Error('clock');
  while(j+1<ps.length&&ps[j+1].t<=t+1e-8)j++;
  const p=r.modes?.['rate-aware']?.source?.p,pa=p?Math.max(t+.1,p.readyAt??t):t,people=ps[j]??null;
  const rs=p?projectFrame(api,cs,p.xyz,people,t).qualified.map(q=>({...q,camera:ids[q.camera],observationId:r.frame+'/'+ids[q.camera],readyAt:pa})):[];
  if(rs.length)rows.push({t,readyAt:pa,rs});
  const f={t,readyAt,players:people,candidates:pa<=readyAt+1e-8?rs:[]};
  const cues={serveCue:serve.push(f),endingCue:ending.push(f),bounceCue:bounce.push(f)};
  for(const s of segments)s.push({...f,...cues});
 }
 const seeds=[];
 for(const e of JSON.parse(fs.readFileSync(journal)).events.filter(e=>e.contactKind==='net_ball').sort((a,b)=>a.t-b.t))if(!seeds.some(q=>Math.abs(q-e.t)<.25))seeds.push(e.t);
 function window(t){
  const rr=rows.filter(q=>Math.abs(q.t-t)<=.75);
  const fit=fitNetEnding(rr);
  return {seed:t,rayFrames:rr.length,mono:rr.filter(q=>q.rs.length===1).length,stereo:rr.filter(q=>q.rs.length===2).length,...fit};
 }
 const scanned=seeds.map(window);
 // Reference loaded only after the blind seed scan and segmentation.
 const refs=JSON.parse(fs.readFileSync(reference)).rows.filter(q=>q.outcome&&[2,12,20,52].includes(q.id));
 const focused=refs.map(q=>({id:q.id,referenceWinner:q.outcome.winnerSide,referenceSeeded:true,...window(q.outcome.terminalTime)}));
 const seg=segments.map((s,i)=>({gap:[.35,.65][i],...s.report()}));
 const report={frames:n,cadence,segmentation:seg,serve:serve.report(),ending:ending.report(),seedCount:seeds.length,scanned,focused,confirmedPoints:0,score:null,limitations:['Separate causal-clock direct-ray segmentation comparison; no MHT selected path in this audit.','Net scan offline, previous MHT proposal seeds, reference-seeded diagnostic separate.','Projected floor is not observed. No local outcome verifier or score fed from these hypotheses.','No physical device imagery, no independent full score.']};
 fs.writeFileSync(out,JSON.stringify(report,null,2));
 console.log(JSON.stringify({frames:n,cadence,segmentation:seg.map(q=>({gap:q.gap,counts:q.counts,phase:q.phase})),seedCount:seeds.length,netFits:scanned.flatMap(q=>q.hypotheses),focused}));
}
main(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
