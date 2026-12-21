'use strict';
// Run counterfactuals on the same scene, without providing the score ledger.
// These perturbations test the estimator's dependencies, not match accuracy.
const fs=require('node:fs');
const {render}=require('./rig_pari_replay');
const {estimateRigGame}=require('../../engine/integration/rig-game');
const {cases}=require('./rig_replay');
function controls(scene,people,nearTeam){
 const results={};
 function check(label,{mountSide=1,rotate=false,options={},modify,allowLowConfidence=true,team=nearTeam}={}){
  const {device,stats}=render(scene,people,{rotate,options:{mountSide,minDiameter:2.5,...options}});
  if(modify)modify(device);
  const a=estimateRigGame(device,{nearTeam:team,allowLowConfidence});
  if(a.officialPoints!==null||a.ordinaryPointCount!==0)throw Error('estimate escaped');
  results[label]={visible:stats.stereo+stats.mono,stereo:stats.stereo,
   inputFramesWithRays:device.frames.filter(f=>f.candidates.length).length,
   starts:a.rallies.length,sides:a.rallies.map(p=>p.winnerSide),
   credited:a.estimatedScore.pointCount,games:a.estimatedScore.games,complete:a.complete};
 }
 check('base');
 check('oppositeMount',{mountSide:-1});
 check('rotatedScene',{rotate:true});
 check('rotatedAndRemapped',{rotate:true,team:1-nearTeam});
 check('noBall',{modify:d=>d.frames.forEach(f=>f.candidates=[])});
 check('noFeet',{modify:d=>d.frames.forEach(f=>f.players=null)});
 check('strict',{allowLowConfidence:false});
 check('shiftClock',{modify:d=>{
  d.start+=3000;d.end+=3000;
  const samples=new Set();
  for(const f of d.frames){
   f.t+=3000;f.readyAt+=3000;
   for(const r of f.candidates)r.readyAt+=3000;
   if(f.players&&!samples.has(f.players)){
    samples.add(f.players);f.players.t+=3000;f.players.readyAt+=3000;
   }
  }
 }});
 for(const minDiameter of [3,4])check('threshold'+minDiameter,{options:{minDiameter}});
 for(const [k,options] of Object.entries(cases))if(k!=='nominal')check(k,{options});
 for(let i=1;i<=10;i++)check('noiseSeed'+i,{options:{seed:i}});
 return results;
}
module.exports={controls};
if(require.main===module){
 const [a,b,team,out]=process.argv.slice(2);
 const results=controls(JSON.parse(fs.readFileSync(a)),JSON.parse(fs.readFileSync(b)),Number(team));
 fs.writeFileSync(out,JSON.stringify(results,null,2)+'\n');
 for(const [k,q] of Object.entries(results))console.log(k,q.starts,q.sides.join(','),q.credited,q.games.join('-'));
}
