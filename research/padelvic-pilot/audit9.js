const fs=require('fs');
const {make,ctx}=require('./packets9.js');
const run=ctx.window.SWOOSH.refereeObservationOnly;
const source=JSON.parse(fs.readFileSync('track1.json'));
const bulk=JSON.parse(fs.readFileSync('bulk/track.json'));
const audit=[];
for(const r of source.rallies.slice(0,20)){
 const data=r.id<=2?source:bulk, step=r.id<=2?1:2;
 const frames=r.endframe-r.startframe+1;
 const positionFrameCount=Array.from({length:frames},(_,i)=>data.positions[r.startframe+i]).filter(Boolean).length;
 const diagnostic=r.id>2&&positionFrameCount<.45*frames;
 const counts={};
 for(const mount of diagnostic?['noPlayer']:['face','mesh']){
  const view=make(data,mount==='noPlayer'?'face':mount,r.startframe+(step===2?r.startframe%2:0),r.endframe,step,mount==='noPlayer');
  counts[mount]=run(view.packets,view.cams);
 }
 audit.push({...r,positionFrameCount,rate:50/step,diagnostic,scenarios:counts});
}
fs.writeFileSync('audit9.json',JSON.stringify(audit,null,2));
console.log(JSON.stringify(audit.flatMap(r=>Object.entries(r.scenarios).filter(([_,a])=>a.decision).map(([m,a])=>[r.id,m,a.decision]))));
