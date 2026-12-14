'use strict';
const assert=require('node:assert/strict');
const {createTerminalBounceCues}=require('../engine/vision/terminal-bounce-cues');
const {createPointEnding}=require('../engine/integration/point-ending');
const {camerasForMount}=require('../engine/vision/observability');
const rig=camerasForMount(1).filter(c=>c.side===1);
function rays(p,t){return rig.map(c=>({camera:c.id,side:c.side,origin:c.o,direction:[p[1]-10-c.o[0],p[0]-5-c.o[1],p[2]-c.o[2]],angularSigma:.0001,readyAt:t+.01,provenance:'input_ray'}));}
function run(gap=false){
 const r=createTerminalBounceCues();
 for(let i=0;i<47;i++){
  const t=i*.02,d=t-.12,z=d<0?.0325-4*d-4.905*d*d:d<=.4?.0325+1.962*d-4.905*d*d:.0325+1.2*(d-.4)-4.905*(d-.4)**2;
  const p=[4+.5*t,12+2*t,z];
  r.push({t,readyAt:t+.05,candidates:gap&&i>=15&&i<=19?[]:rays(p,t)});
 }
 return r.report();
}
const good=run(),bad=run(true);
assert.equal(good.counts.doubleBounce,1,JSON.stringify(good));
assert.equal(good.events.find(e=>e.kind==='double_bounce_candidate').conditionalWinnerSide,-1);
assert.equal(good.confirmedPoints,0);assert.equal(bad.counts.doubleBounce,0);
const e=createPointEnding();
for(let i=0;i<120;i++)e.push({t:i*.02,readyAt:i*.02+.1,candidates:[]});
assert.equal(e.report().events.length,0);
console.log('Point ending: two observed bounces, missing segment veto, no end on ball loss alone passed');
function behavioral(resume=false){
 const r=createPointEnding();
 let p=null;
 for(let i=0;i<110;i++){
  const t=i*.02;
  if(i%5===0){
   const shift=2*Math.min(t,.6)+(resume?2*Math.max(0,t-1.3):0);
   p={t,readyAt:t+.01,players:[
    {trackletId:1,xy:[2+shift,2],side:-1,observed:true},
    {trackletId:2,xy:[6+shift,3],side:-1,observed:true},
    {trackletId:3,xy:[2+shift,15],side:1,observed:true},
    {trackletId:4,xy:[6+shift,16],side:1,observed:true}
   ]};
  }
  const moving=t<=.72||resume&&t>=1.32;
  r.push({t,readyAt:t+.05,players:p,candidates:moving?rays([4,12+3*t,1.3],t):[]});
 }
 return r.report();
}
const pause=behavioral(),continuation=behavioral(true);
assert.equal(pause.events.length,1,JSON.stringify(pause));
assert.equal(pause.events[0].winnerSide,null);
assert.equal(pause.events[0].scoreEligible,false);
assert.equal(continuation.events.length,0,JSON.stringify(continuation));
assert(continuation.counts.continuedMotionVeto>0);
console.log('Point ending behavior: pause candidate, subsequent play veto, unknown winner preserved');

function walking({mode='proposal',resume=false,withPlayers=true,slow=false}={}){
 const detector=createPointEnding({mode});
 let people;
 for(let i=0;i<100;i++){
  const t=i*.02;
  if(i%5===0&&withPlayers){
   people={t,readyAt:t+.01,players:[0,1,2,3].map(j=>({
    trackletId:j,side:j<2?-1:1,xy:[1+j+2*Math.min(t,slow?.6:2),j<2?3:16]
   }))};
  }
  const moving=t<=.72||resume&&t>=1.14;
  detector.push({t,readyAt:t+.05,players:people,candidates:moving?rays([4,12+3*t,1.3],t):[]});
 }
 return detector.report();
}
assert.throws(()=>createPointEnding({mode:'guess'}));
assert.equal(walking({mode:'strict'}).events.length,0);
assert.equal(walking({withPlayers:false}).events.length,0);
const proposed=walking(),stopped=walking({slow:true}),resumed=walking({resume:true});
assert.equal(proposed.events.length,1);
assert.equal(proposed.events[0].reason,'motion_break_after_activity');
assert.equal(proposed.events[0].evidence.quiet,false);
assert.equal(proposed.events[0].winnerSide,null);
assert.equal(proposed.events[0].scoreEligible,false);
assert(stopped.events[0].rankingScore>proposed.events[0].rankingScore);
assert.equal(resumed.events.length,0);
assert(resumed.counts.continuedMotionVeto>0);
console.log('Point proposals: walking players, graded slowdown, motion veto, and unknown winner passed');
