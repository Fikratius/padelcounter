'use strict';
// Archive -> scene -> four optical channels -> device-only frame -> live runtime.
// Only this bench has scene access. It never uses references, audio or the old ray list.
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib');
const {createLiveRuntime}=require('../../engine/integration/live-runtime');
const {createSensor}=require('./rig_sensor');
const {uniqueStereo}=require('../../engine/vision/ray-flight');
const cases={
 nominal:{}, fourRequired:{requireFour:true}, wireOverPupil:{phaseZ:.008},
 shifted:{phaseY:.009,phaseZ:.006}, narrowCell:{pitch:.043,wire:.004},
 housing:{recess:.0035}, vibration:{vibration:.006},
 largerBlockers:{bodyRadius:.37}, exposure:{exposure:.004}, light:{glare:true,contrast:.68},
 calibration:{yawBias:.15*Math.PI/180,k1:-.008}, sync:{skew:.004}, network:{drop:.02,burst:true,delivery:.29,delayJitter:.10},
 outage:{blind:'-1:0'}, clutter:{clutter:.003}, lowNoise:{noisePx:.07},
 combined:{phaseY:.008,phaseZ:.004,noisePx:.36,exposure:.002,glare:true,contrast:.76,
  yawBias:.001,k1:-.003,skew:.002,vibration:.005,drop:.01,burst:true,delivery:.28,delayJitter:.09,
  bodyRadius:.30,recess:.003,clutter:.002}
};
function* lines(file){
 const raw=fs.readFileSync(file);
 const s=(file.endsWith('.gz')?zlib.gunzipSync(raw):raw).toString('utf8');
 for(const line of s.split('\n'))if(line)yield JSON.parse(line);
}
function players(row){
 const list=[];
 for(const p of row.players.slice().sort((a,b)=>(b.score??1)-(a.score??1))){
  if(p.observed===false||!Array.isArray(p.xy))continue;
  const [x,y]=p.xy;
  if(!(x>=0&&x<=10&&y>=0&&y<=20))continue;
  if(list.some(([a,b])=>Math.hypot(a-x,b-y)<.55))continue;
  list.push([x,y]);
 }
 return list;
}
function readScene(dir,people,start,end){
 const meta=JSON.parse(fs.readFileSync(path.join(dir,'source-manifest.json')));
 if(!(start>=0&&end>start&&end<=meta.duration+1e-8))throw Error('invalid interval');
 const ps=[];
 for(const row of lines(people)){
  if(row.t>=end)break;
  if(row.t<start-.51)continue;
  if(ps.length&&row.t<=ps.at(-1).time)throw Error('invalid player clock');
  ps.push({time:row.t,points:players(row)});
 }
 if(!ps.length)throw Error('no player observations');
 let i=-1,tick=0;
 const scene=[];
 for(const row of lines(path.join(dir,'source-and-virtual.jsonl.gz'))){
  if(row.t>=end)break;
  if(row.frame!==tick++||Math.abs(row.t-row.frame/50)>1e-6)throw Error('expected contiguous 50 Hz reconstruction');
  if(row.t<start)continue;
  while(ps[i+1]?.time<=row.t+1e-8)i++;
  const p=row.modes?.['rate-aware']?.source?.p;
  const people=ps[i];
  scene.push({t:row.t,tick:row.frame,xyz:p?.xyz??null,sourceReadyAt:p?.readyAt??row.t,
   peopleTime:people?.time??row.t,peopleXY:people&&row.t-people.time<=.51?people.points:null});
 }
 if(scene.length!==Math.ceil(end*50-1e-6)-Math.ceil(start*50-1e-6))throw Error('incomplete scene');
 return scene;
}
function count(obj,key){obj[key]=(obj[key]??0)+1;}
function evaluate(scene,options,{live=false,trace=null,progress=false}={}){
 const rig=createSensor(options);
 const rt=live?createLiveRuntime({mountSide:rig.opt.mountSide,graphPeriod:.5,graphPaths:2,
  automaticScore:true,monoNetDrop:true,doubleBounceScore:true,mixedBounceScore:true,
  mhtOptions:{neuralWeight:0,embeddingWeight:0},estimatedScoreConfig:{started:false,nearTeam:null}}):null;
 const fresh=()=>({source:0,any:0,stereo:0});
 const stats={frames:0,source:0,late:0,sourceWithFour:0,velocityKnown:0,visible:0,stereo:0,
  direct:fresh(),mesh:fresh(),nearNet:fresh(),triangulated:0,uniqueWithin25cm:0,clutter:0,
  cameras:Object.fromEntries(rig.cameras.map(c=>[c.id,{mesh:c.mesh,received:0,reasons:{}}]))};
 const frames=[],view=[],events=[];
 let currentGap=0,peakGap=0;
 const started=performance.now();
 for(const row of scene){
  const {frame,packets,diagnostics,complete,motionKnown}=rig.step(row);
  stats.frames++;
  let hits=0;
  for(const [j,c] of rig.cameras.entries()){
   const q=stats.cameras[c.id];
   q.received+=+packets[j].delivered;
   if(!row.xyz)continue;
   const code=diagnostics[c.id].reason;
   count(q.reasons,code);
   hits+=+(code==='visible');
  }
  stats.clutter+=frame.candidates.length-hits;
  if(row.xyz){
   stats.source++;stats.late+=+(row.sourceReadyAt>frame.readyAt);
   stats.sourceWithFour+=+complete;stats.velocityKnown+=+motionKnown;
   const d=row.xyz[1]-10;
   const pair=stats[rig.opt.mountSide*d>=0?'direct':'mesh'];
   pair.source++;pair.any+=+(hits>0);pair.stereo+=+(hits===2);
   if(Math.abs(d)<1){stats.nearNet.source++;stats.nearNet.any+=+(hits>0);stats.nearNet.stereo+=+(hits===2);}
   stats.visible+=+(hits>0);stats.stereo+=+(hits===2);
   const p=uniqueStereo(frame.candidates);
   if(p){
    stats.triangulated++;
    stats.uniqueWithin25cm+=+(Math.hypot(...p.xyz.map((x,k)=>x-row.xyz[k]))<=.25);
   }
  }
  currentGap=hits?0:currentGap+1;peakGap=Math.max(currentGap,peakGap);
  if(trace){
   frames.push(JSON.stringify(frame));
   view.push([row.t,row.xyz,row.peopleXY??[],diagnostics]);
  }
  if(rt){
   const q=rt.push(frame);
   if(q.boundaries.length||q.autoEstimate||q.serveCue||q.bounceCue)
    events.push({t:q.t,boundaries:q.boundaries,estimate:q.autoEstimate,serve:q.serveCue,bounce:q.bounceCue});
  }
  if(progress&&stats.frames%20000===0)console.log(stats.frames,stats.visible,Math.round((performance.now()-started)/1000));
 }
 stats.longestGapSeconds=peakGap/50;
 if(trace){
  fs.writeFileSync(trace+'.jsonl',frames.join('\n')+'\n');
  fs.writeFileSync(trace+'.view.json',JSON.stringify({opt:rig.opt,cameras:rig.cameras,rows:view}));
 }
 const report=rt?.report();
 const runtime=rt?{metrics:report.metrics,automatic:report.automaticScore,serves:report.serveCues.counts,
  display:report.display,verifiedPoints:report.verifiedPoints,events}:null;
 return {start:scene[0].t,endExclusive:scene.at(-1).t+.02,options:rig.opt,stats,runtime,
  elapsedSeconds:(performance.now()-started)/1000,physicalCapture:false,clockCertified:false,scoreCertified:false};
}
function run(dir,people,out,side='1',start='0',end='4388.04',mode='live',which='nominal'){
 if(!['live','trace','matrix','optics'].includes(mode)||!Object.hasOwn(cases,which))throw Error('invalid mode or case');
 const scene=readScene(dir,people,Number(start),Number(end));
 fs.mkdirSync(path.dirname(out),{recursive:true});
 const matrix=mode==='matrix';
 const results={};
 for(const [label,opts] of Object.entries(matrix?cases:{[which]:cases[which]})){
  const r=evaluate(scene,{...opts,mountSide:Number(side)},{live:mode==='live',trace:mode==='trace'?out:null,progress:true});
  if(matrix)results[label]=r;
  else fs.writeFileSync(out+'.json',JSON.stringify(r,null,2)+'\n');
  console.log(label,r.stats.frames,r.stats.visible,r.stats.stereo,r.stats.triangulated,r.runtime?.automatic?.counts?.estimates);
 }
 if(matrix)fs.writeFileSync(out+'.json',JSON.stringify(results,null,2)+'\n');
}
module.exports={readScene,evaluate,cases};
if(require.main===module)run(...process.argv.slice(2));
