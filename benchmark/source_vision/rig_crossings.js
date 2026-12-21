'use strict';
// Separate engineering controls for unseen handoffs. Never double the
// sample rate of the 50 Hz archive or score a synthetic flight as real.
const {createSensor}=require('./rig_sensor');
const fs=require('node:fs');
const scenarios=[
 {name:'flat',x:5,z:1.04,speed:14},
 {name:'wide',x:8.4,z:1.1,speed:14},
 {name:'lob',x:5,z:3.6,speed:10},
 {name:'smash',x:6.4,z:1.7,speed:28,vz:-4},
 {name:'blocked',x:5,z:1.04,speed:14,blocker:true},
 {name:'net',x:6.6,z:.54,speed:12,stopped:true}
];
function flight(scene,mountSide,fps,phase,options={}){
 const sensor=createSensor({mountSide,...options});
 // u is time relative to the nominal net plane crossing. Gravity
 // operates in each arc. In the net control the ball recoils and falls.
 let before=null,after=null,preStereo=null,postStereo=null;
 const totals={one:0,two:0,neither:0};
 for(let i=0;i<fps;i++){
  const t=(i+phase)/fps,u=t-.5;
  const stopped=scene.stopped&&u>=0;
  const z=scene.z+(stopped?-.5:scene.vz??0)*u-4.905*u*u;
  const y=stopped?9.967-1.6*u:10+scene.speed*u;
  if(z<.0325||y<0||y>20)continue;
  const players=[[1,4],[9,4],[2,16],scene.blocker?[5,11.1]:[8,16]];
  const q=sensor.step({tick:i,t,xyz:[scene.x,y,z],peopleXY:players});
  const n=q.frame.candidates.length;
  totals[n===2?'two':n?'one':'neither']++;
  if(!n)continue;
  if(u<0){before=u;if(n===2)preStereo=u;}
  else{after??=u;if(n===2)postStereo??=u;}
 }
 const gap=(a,b)=>a==null||b==null?null:Math.round((b-a)*1000);
 return {gap:gap(before,after),stereoGap:gap(preStereo,postStereo),...totals};
}
function sweep(){
 const rows=[];
 for(const scene of scenarios)for(const mountSide of [1,-1])for(const fps of [50,100]){
  const steps=Array.from({length:10},(_,i)=>flight(scene,mountSide,fps,i/10));
  const stats=key=>{
   const a=steps.map(s=>s[key]).filter(n=>n!=null).sort((a,b)=>a-b);
   return {supported:a.length,minMs:a[0]??null,medianMs:a[Math.floor(a.length/2)]??null,maxMs:a.at(-1)??null};
  };
  rows.push({scene:scene.name,mountSide,fps,phases:steps.length,any:stats('gap'),stereo:stats('stereoGap')});
 }
 return {synthetic:true,scoreEligible:false,scenarios,rows};
}
module.exports={flight,sweep};
if(require.main===module)fs.writeFileSync(process.argv[2],JSON.stringify(sweep(),null,2)+'\n');
