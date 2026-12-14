'use strict';
// Reference-blind diagnostic of the local contacts. Do not construct
// a verified live_exchange or covered suffix from proxy positions.
const fs=require('node:fs');
const {evaluate}=require('../../engine/integration/rally-outcome');
const stamp=t=>[Math.floor(t/3600),Math.floor(t/60)%60,Math.floor(t)%60].map(n=>String(n).padStart(2,'0')).join(':');
function run(input,out){
 const r=JSON.parse(fs.readFileSync(input));
 const cases=r.cases.map((c,i)=>{
  const e=c.event,after=c.positions.filter(p=>p.t>e.t&&p.t<=e.t+1);
  const ownGround=after.filter(p=>Math.sign(p.xyz[1]-10)===e.side&&p.xyz[2]+p.sigma<=.12);
  const continued=[];
  for(let j=2;j<after.length;j++){
   const a=after[j-2],b=after[j],dt=b.t-a.t;
   if(dt>=.039&&dt<=.12&&after.slice(j-2,j+1).every(p=>Math.sign(p.xyz[1]-10)===e.side&&p.xyz[2]-p.sigma>.9)&&-e.side*(b.xyz[1]-a.xyz[1])/dt>3)
    continued.push({start:a.t,end:b.t,xyz:b.xyz});
  }
  const decision=evaluate({id:'local:'+i,ballId:'unknown',live:null,paths:[],coverage:null,asOf:e.readyAt});
  return {timecode:stamp(e.t),event:e,observedOwnGroundProxies:ownGround.length,continuedMotionAlternatives:continued,decision,reviewReason:continued.length?'continued_play_alternative':!ownGround.length?'no_observed_terminal_floor':'missing_live_exchange_or_suffix',scoreEligible:false};
 });
 const result={frames:r.frames,physicalSeeds:r.seeds,scanned:r.scanned,localFits:r.fits.length,cases,ordinaryPoints:0,officialScore:null,limitations:['No independently confirmed live exchange or decisive suffix. Continued motion can be a different ball; it is a veto alternative, not a confirmed continuation.','Reference outcomes not used. Offline full-clock seed scan, not live point recognition.']};
 fs.writeFileSync(out,JSON.stringify(result,null,2));console.log(JSON.stringify(result));
}
run(...process.argv.slice(2));
