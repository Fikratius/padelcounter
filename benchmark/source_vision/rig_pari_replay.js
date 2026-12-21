'use strict';
const fs=require('node:fs');
const {createSensor}=require('./rig_sensor');
function render(scene,people,{rotate=false,options={},trace=false}={}){
 const sensor=createSensor(options),view=[],frames=[];
 const transform=([x,y])=>rotate?[10-x,20-y]:[x,y];
 let index=-1;
 const intervals=people.slice(1).map(([t],i)=>t-people[i][0]).sort((a,b)=>a-b);
 if(intervals.some(dt=>!(dt>0)))throw Error('invalid player clock');
 const maxAge=Math.min(.5,Math.max(.25,(intervals[Math.floor(intervals.length/2)]??0)+.02));
 const stats={frames:0,source:0,four:0,sourceFour:0,mono:0,stereo:0};
 for(const [tick,[t,p]] of scene.positions.entries()){
  while(people[index+1]?.[0]<=t)index++;
  const pair=people[index],peopleTime=pair?.[0]??t;
  const peopleXY=pair&&t-peopleTime<=maxAge?pair[1].map(([x,y])=>transform([x,20-y])):null;
  const xyz=p?[...transform(p),p[2]]:null;
  const {frame,complete,diagnostics}=sensor.step({tick,t,xyz,peopleTime,peopleXY});
  stats.frames++;stats.four+=+complete;
  if(p){
   stats.source++;stats.sourceFour+=+complete;
   const n=Object.values(diagnostics).filter(q=>q.reason==='visible').length;
   if(n===1)stats.mono++;
   if(n===2)stats.stereo++;
  }
  frames.push(frame);
  if(trace)view.push([t,xyz,peopleXY,diagnostics]);
 }
 const {start,end}=scene;
 const device={start,end,mountSide:sensor.opt.mountSide,frames};
 return {device,stats,view:{opt:sensor.opt,cameras:sensor.cameras,rows:view}};
}
module.exports={render};
if(require.main===module){
 const [a,b,out,mountSide='1',minDiameter='4',rot='0']=process.argv.slice(2);
 const {device,stats,view}=render(JSON.parse(fs.readFileSync(a)),JSON.parse(fs.readFileSync(b)),
  {options:{mountSide:+mountSide,minDiameter:+minDiameter},rotate:rot==='1',trace:true});
 fs.writeFileSync(out+'.rays.json',JSON.stringify(device));
 fs.writeFileSync(out+'.view.json',JSON.stringify(view));
 fs.writeFileSync(out+'.stats.json',JSON.stringify(stats));
 console.log(stats);
}
