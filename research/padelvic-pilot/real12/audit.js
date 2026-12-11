const {ctx, data}=require('../packets-real10.js'),fs=require('fs'),vm=require('vm');
const old=fs.readFileSync('SWOOSH-PadelVic-real-match.html','utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
const a=old.indexOf('function refereeObservationOnly('),b=old.indexOf('const clearReplay=',a);
vm.runInContext(old.slice(a,b).replace('context.nativeTrack??reconstruction','context.pairStereo11??context.nativeTrack??reconstruction')+fs.readFileSync('real11/core.js','utf8'),ctx);
const project=vm.runInContext('packets11',ctx),judge=vm.runInContext('judgeSwoosh11',ctx);
const full=require('../real10/full/track-54.json'),bulk=require('../bulk/track.json');
const oldResults=require('../real10/results.json');
const packed=[]; const players=require('./positions.json');
for(const r of oldResults){
 const src=r.id<=2?data:r.id<=20?bulk:full; const source={...src,positions:players};
 const modes={};
 for(const baseline of [.12,.22]){
  const {frames,cams,...stats}=project(source,r,baseline);
  const tested=stats.withPositions>=.45*frames.length;
  modes[baseline]={stats,tested,frames:tested?frames:[],verdict:tested?judge(frames,cams):null};
 }
 packed.push({id:r.id,startframe:r.startframe,endframe:r.endframe,rate:r.rate,modes,native:r.native.decision});
}
fs.writeFileSync('real12/replay.json',JSON.stringify({rows:packed,reference:require('../real10/reference.json'),coverage:require('./coverage.json'),positions:Object.fromEntries(Object.entries(players).map(([k,v])=>[k,v.slice(8)]))}));
for(const b of [.12,.22]){
 const t=packed.filter(r=>r.modes[b].tested);
 console.log('baseline',b,'tested',t.length,'scored',t.filter(r=>r.modes[b].verdict.decision).map(r=>[r.id,r.modes[b].verdict.decision]));
 console.log('controls', [2,10,12,17,20,54].map(i=>[i,packed[i-1].modes[b].tested,packed[i-1].modes[b].stats]));
}
