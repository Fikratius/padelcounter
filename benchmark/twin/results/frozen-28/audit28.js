'use strict';
// Post-score analysis of frozen service-window logs. No new scores or thresholds.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve(process.argv[2]);
const read=file=>JSON.parse(fs.readFileSync(path.join(root,file),'utf8'));
const src=path.join(root,'snapshot');
const {buildDevice}=require(path.join(src,'benchmark/twin/replay'));
const {observe}=require(path.join(src,'engine/vision/rig-game'));
const pred=read('game28.refined.pred.json'),checked=read('game28.refined.check.json');
const {device}=buildDevice(read('game28/video.json'),read('game28/clock.json'),
  read('game28-tracks.jsonl'),pred.start,read('game28-feet.json'),read('snapshot/calibration.json'));
const {ball,poses}=observe({...device,frames:device.frames.filter(f=>f.readyAt<=device.end)});
const trace=read('game28.verification.json').startWindows;
const median=xs=>xs.slice().sort((x,y)=>x-y)[Math.floor(xs.length/2)];
const round=x=>x==null?null:Math.round(x*1000)/1000;
const windows=trace.map(w=>{
  const frames=poses.filter(p=>p.t>=w.start-1.6&&p.t<=w.end);
  const front=[],servers=[];
  for(const p of frames){
    const own=p.feet.filter(f=>f.side===w.side),other=p.feet.filter(f=>f.side!==w.side);
    const partner=own.filter(f=>f.d<5.8);
    if(partner.length!==1||other.length!==2||other.some(f=>f.d<5.7))continue;
    front.push(partner[0].x);
    const server=own.find(f=>f.d>=6.8);
    if(server&&p.t>=w.start-1)servers.push(server.x);
  }
  const x=median(servers),y=median(front),failed=[];
  if(front.length<3||front.length<frames.length*.5||servers.length<2)failed.push('formation_or_server_visibility');
  if(x!=null){
    if(Math.abs(x)<.35)failed.push('server_near_center');
    if(w.originX*x<=0)failed.push('opposite_flank');
    if(Math.abs(w.originX-x)>2.1)failed.push('lateral_distance');
    if(median(servers.map(v=>Math.abs(v-x)))>.6)failed.push('server_motion');
  }
  if(y!=null&&median(front.map(v=>Math.abs(v-y)))>.65)failed.push('partner_motion');
  assert.equal(!failed.length,w.stage==='accepted');
  return {...w,poses:frames.length,formed:front.length,serverObservations:servers.length,serverX:round(x),failed};
});
const out={windows:[],repeatChecks:[]};
let lo=pred.start;
for(const r of checked.rows.filter(p=>p.event!=null)){
 const interval=windows.filter(w=>w.start>=lo&&w.start<r.scoreUpdate);
 const groups=[];
 for(const w of interval){
   const g=groups.at(-1);
   if(!g||w.start-g.last>1||g.first.stage!==w.stage)groups.push({first:w,count:1,last:w.start});
   else {g.last=w.start;g.count++;}
 }
 out.windows.push({event:r.event,lo,hi:r.scoreUpdate,groups});
 lo=r.scoreUpdate;
}
for(const [i,p] of pred.rallies.entries()){
 const prev=pred.rallies[i-1];
 if(!prev||p.start-prev.start>14||p.serve.side!==prev.serve.side||p.serve.serverX*prev.serve.serverX<=0)continue;
 const inter=ball.filter(q=>q.t>prev.serve.observedUntil+.8&&q.t<p.start-.7);
 out.repeatChecks.push({from:prev.start,to:p.start,otherHalf:inter.filter(q=>q.side!==p.serve.side).map(q=>q.t),
    close:inter.filter(q=>q.side===p.serve.side&&q.d>0&&q.d<4).map(q=>q.t)});
}
fs.writeFileSync(path.join(root,'windows.json'),JSON.stringify(out,null,2)+'\n');
for(const w of out.windows)console.log(w.event,w.groups.map(g=>[g.first.start,g.first.serverX,g.first.failed,g.count]));
console.log(out.repeatChecks);
