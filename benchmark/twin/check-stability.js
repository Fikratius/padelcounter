'use strict';
// Post-detection robustness on the same recorded clip. Compare to the
// unperturbed prediction, without the reference scoreboard or reconstruction.
const fs=require('node:fs');
const path=require('node:path');
const {buildDevice}=require('./replay');
const {estimateRigGame}=require('../../engine/integration/rig-game');

function measure(root,clip,firstSeed=70000,count=8){
  const read=file=>JSON.parse(fs.readFileSync(path.join(root,file),'utf8'));
  const video=read(clip+'/video.json'),clock=read(clip+'/clock.json');
  const input=read(clip+'-tracks.jsonl'),feet=read(clip+'-feet.json');
  const calibration=read('calibration.json');
  const {start,nearTeam}=read(clip+'.refined.pred.json');
  function score(tracks){
    const {device}=buildDevice(video,clock,tracks,start,feet,calibration);
    const result=estimateRigGame(device,{nearTeam,allowMonoNet:true,departures:true});
    return {starts:result.rallies.length,complete:result.complete,
      winners:result.rallies.map(p=>p.credited?p.winnerSide:null)};
  }
  const base=score(input);
  const variants=[];
  for(const kind of ['jitter_0.5px','drop_5pct']){
    for(let i=0;i<count;i++){
      let seed=firstSeed+i;
      const random=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
      const frames=input.frames.map(row=>row.map(([u,v,p])=>{
        if(!p)return [u,v,p];
        if(kind==='drop_5pct')return random()<.05?[-1,-1,0]:[u,v,p];
        const move=(x,n)=>Math.max(0,Math.min(1,x+(random()-.5)/n));
        return [move(u,video.width),move(v,video.height),p];
      }));
      const test=score({...input,frames});
      variants.push({kind,seed:firstSeed+i,...test,unchanged:JSON.stringify(test)===JSON.stringify(base)});
    }
  }
  const result={base,withoutLocalSearch:score(read(clip+'-cnn.jsonl')),variants};
  fs.writeFileSync(path.join(root,clip+'.stability.json'),JSON.stringify(result,null,2)+'\n');
  for(const kind of new Set(variants.map(v=>v.kind)))
    console.log(kind,variants.filter(v=>v.kind===kind&&v.unchanged).length,'/',count);
}
if(require.main===module)measure(process.argv[2],process.argv[3]||'next',Number(process.argv[4]||70000));
