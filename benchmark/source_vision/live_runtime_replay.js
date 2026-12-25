'use strict';
// Causal-clock replay of simulated bearings, not live physical camera input.
const fs=require('node:fs'),zlib=require('node:zlib'),rl=require('node:readline'),{performance}=require('node:perf_hooks');
const {createLiveRuntime}=require('../../engine/integration/live-runtime');
const {optics,projectFrame}=require('./optical_recovery_full');
async function* records(p){for await(const s of rl.createInterface({input:fs.createReadStream(p).pipe(zlib.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
async function run(archive,players,out,mode='optimistic',auto='off'){
 const manifest=JSON.parse(fs.readFileSync(archive+'/source-manifest.json')),api=optics(),cs=api.makeSwoosh14(.12,25).map(c=>({...c,position:api.V(.015+(c.s===1?.06:0),c.position.y,c.position.z)}));
 const ids={'П1':'1:0','П2':'1:1','Л1':'-1:0','Л2':'-1:1'},ps=[];
 for await(const p of records(players))ps.push({t:p.t,readyAt:p.t+.1,valid:p.players.length===4&&p.players.filter(q=>q.side===-1).length===2,players:p.players.map(q=>({xy:q.xy,side:q.side,observed:q.observed,trackletId:q.trackletId}))});
 const runtime=createLiveRuntime({graphPeriod:.5,graphPaths:2,mhtOptions:{neuralWeight:0,embeddingWeight:0},automaticScore:['auto','mono','terminal','mixed','floor'].includes(auto),monoNetDrop:['mono','terminal','mixed','floor'].includes(auto),doubleBounceScore:['terminal','mixed','floor'].includes(auto),mixedBounceScore:auto==='mixed'||auto==='floor',robustBounce:auto==='floor',estimatedScoreConfig:['auto','mono','terminal','mixed','floor'].includes(auto)?{started:false,nearTeam:null}:null});
 let frames=0,index=-1,source=0,rayFrames=0,deadlineExcluded=0,started=performance.now();
 for await(const r of records(archive+'/source-and-virtual.jsonl.gz')){
  const t=r.t,watermark=t+(mode==='archived'?.5:.35);
  if(r.frame!==frames++)throw Error('clock');
  while(index+1<ps.length&&ps[index+1].t<=t+1e-8)index++;
  const p=r.modes?.['rate-aware']?.source?.p;
  const people=index>=0?ps[index]:null;
  // Optimistic product-like delivery is a counterfactual, explicitly
  // separate from the archived .55s nominal source pipeline.
  const availableAt=p?Math.max(t+(mode==='archived'?.25+(manifest.sourceDelay??0):.10),p.readyAt??t):t;
  const rays=p?projectFrame(api,cs,p.xyz,people,t).qualified:[];
  source+=+!!p;rayFrames+=+!!rays.length;deadlineExcluded+=+(rays.length>0&&availableAt>watermark+1e-8);
  runtime.push({t,readyAt:watermark,players:people,candidates:rays.map(q=>({...q,camera:ids[q.camera],observationId:r.frame+'/'+ids[q.camera],readyAt:availableAt}))});
  if(frames%40000===0)console.log(mode,frames,'elapsed_s',((performance.now()-started)/1000).toFixed(1));
 }
 const result=runtime.report();
 fs.writeFileSync(out,JSON.stringify({mode,source,rayFrames,deadlineExcluded,elapsedSeconds:(performance.now()-started)/1000,...result,limitations:['Automatic score audit does not assume start or team mapping for real footage.','Virtual rays from reconstructed source positions, no physical camera pixels.','Optimistic lane assumes 100ms nominal delivery with 350ms playout, but retains stored late pair availability; not measured latency.','Player positions from existing offline detector; 100ms assumed availability; no identity labels supplied.','Archived lane uses old nominal .25s + sourceDelay delivery.','No automatic verified event producer. CPU timings exclude image inference, network and actual display.']},null,2));
 console.log(JSON.stringify({mode,source,rayFrames,deadlineExcluded,metrics:result.metrics,timing:result.timingMs,display:result.display}));
}
run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
