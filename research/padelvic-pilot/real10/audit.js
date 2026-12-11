const {make,ctx}=require('../packets-real10.js'),fs=require('fs'),vm=require('vm');
const source=JSON.parse(fs.readFileSync('track1.json')),bulk=JSON.parse(fs.readFileSync('bulk/track.json')),cal=JSON.parse(fs.readFileSync('calibration.json'));
const run=ctx.window.SWOOSH.refereeObservationOnly;
const rebuild=vm.runInContext('nativeRebuild10',ctx);
const limit=Number(process.argv[2]??20);
const full=limit>20?JSON.parse(fs.readFileSync('real10/full/track-'+limit+'.json')):null;
if(full){
 const both=[1,2].map(n=>JSON.parse(fs.readFileSync('real10/full/fast'+n+'-'+limit+'.json')).completed);
 for(let id=21;id<=limit;id++)if(!both.every(x=>x.includes(id)))throw Error('Missing decoded interval #'+id);
 fs.writeFileSync('real10/extra-tracks.json',JSON.stringify(full.tracks.filter(x=>x.frame>=source.rallies[20].startframe)));
}
const audit=[];
for(const r of source.rallies.slice(0,limit)){
 const data=r.id<=2?source:r.id<=20?bulk:full, step=r.id<=2?1:2;
 const frames=r.endframe-r.startframe+1;
 const positionFrameCount=Array.from({length:frames},(_,i)=>data.positions[r.startframe+i]).filter(Boolean).length;
 const track=data.tracks.filter(x=>x.frame>=r.startframe&&x.frame<=r.endframe);
 const nativeTrack=rebuild(track,cal), samples=[];
 for(let f=r.startframe+(step===2?r.startframe%2:0);f<=r.endframe;f+=step)samples.push({t:f/50,observations:[]});
 const native=run(samples,[],{nativeTrack});
 const virtual={};
 for(const m of ['face','mesh']){
  if(positionFrameCount<.45*frames)continue;
  const view=make(data,m,r.startframe+(step===2?r.startframe%2:0),r.endframe,step);
  virtual[m]=run(view.packets,view.cams);
 }
 audit.push({...r,positionFrameCount,rate:50/step,nativePoints:nativeTrack.length,native,virtual});
}
fs.writeFileSync('real10/results.json',JSON.stringify(audit,null,2));
console.log(JSON.stringify(audit.map(x=>[x.id,x.nativePoints,x.native.events.length,x.native.decision?.kind??null,x.native.decision?.winnerSide??null, x.virtual.mesh?.decision?.winnerSide??null])));
