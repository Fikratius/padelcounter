'use strict';
// Evaluate completed replays only. No reference data is accessible to the detector.
const fs=require('node:fs'),path=require('node:path');
const {createRigRallies}=require('./rig_rallies');

function detect(file,mountSide){
 const detector=createRigRallies({mountSide});
 for(const line of fs.readFileSync(file,'utf8').split('\n'))if(line)detector.push(JSON.parse(line));
 return detector.report();
}
function audit(rows,attempts,intervals){
 const unused=new Set(attempts);
 const windows=intervals.map(({id,start,end})=>{
  const matches=[...unused].filter(q=>Math.abs(q.t-start)<=.5);
  const event=matches.length===1?matches[0]:null;
  if(event)unused.delete(event);
  const t0=Math.round(end*1000)-750;
  const frames=rows.filter(([t])=>Math.round(t*1000)>=t0&&Math.round(t*1000)<t0+1500);
  if(frames.length!==75||frames.some(([t],i)=>Math.round(t*1000)!==t0+10+i*20))
   throw Error('expected 75 complete PadelVic frames at 50 Hz around interval '+id);
  const stats={source:0,late:0,mono:0,stereo:0};
  for(const [,xyz,,diagnostics] of frames){
   if(!xyz)continue;
   stats.source++;
   const channels=Object.values(diagnostics);
   const seen=channels.filter(q=>q.reason==='visible').length;
   stats.late+=+channels.every(q=>q.reason==='late_source');
   stats.mono+=+(seen===1);stats.stereo+=+(seen===2);
  }
  return {id,start,end,possibleServe:event?.t??null,...stats};
 });
 return {windows,unmatched:[...unused].map(a=>a.t)};
}
function main(dir){
 const read=name=>JSON.parse(fs.readFileSync(path.join(dir,name+'.json'),'utf8'));
 const setups=[['nominal','plus',1],['mirror','minus',-1]];
 const observed=setups.map(([key,,side])=>detect(path.join(dir,key+'.jsonl'),side));
 const intervals=require('./reference_inventory.json').rows.filter(q=>q.id>=10&&q.id<=15);
 const summary={physicalCapture:false,source:'PadelVic',windowSeconds:[136,270],orientations:{}};
 for(const [i,[key,label,side]] of setups.entries()){
  const {opt,rows}=read(key+'.view'),report=observed[i];
  if(side!==opt.mountSide||rows.length!==report.counts.frames)throw Error('mismatched trace');
  const score=name=>{
   const {stats,runtime,options}=read(name+'-'+label);
   if(options.mountSide!==side)throw Error('mismatched mount');
   return {stats,selected:runtime.metrics.selected,automatic:runtime.automatic.counts,
    verifiedPoints:runtime.verifiedPoints,display:runtime.display.points};
  };
  const matrix=Object.fromEntries(Object.entries(read('matrix-'+label)).map(([k,{stats:s}])=>
   [k,{visible:s.visible,stereo:s.stereo,triangulated:s.triangulated}]));
  summary.orientations[label]={mountSide:side,full:score('full'),clip:score('padelvic-window'),matrix,
   advisory:report.counts,...audit(rows,report.serves,intervals)};
 }
 return summary;
}
if(require.main===module)process.stdout.write(JSON.stringify(main(process.argv[2]),null,2)+'\n');
module.exports={audit,detect};
