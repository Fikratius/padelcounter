'use strict';
const assert=require('node:assert/strict');
const {createLiveServeCues}=require('../engine/integration/live-serve-cues');
const {camerasForMount}=require('../engine/vision/observability');
const cameras=camerasForMount(1).filter(c=>c.side===-1);
const people=[{trackletId:1,xy:[3,2.4],side:-1},{trackletId:2,xy:[8,3],side:-1},{trackletId:3,xy:[7,16],side:1},{trackletId:4,xy:[2,15],side:1}];
function run(future=false){
 const tr=createLiveServeCues();
 for(let i=0;i<30;i++){
  const t=i*.02,dt=t-.4,xyz=[3,2.4+7*dt,.7+dt-4.905*dt*dt],readyAt=t+.05;
  const players=i%10===0?{t,readyAt:future?t+2:t+.01,players:people}:null;
  const candidates=i>=20?cameras.map(c=>({camera:c.id,side:c.side,origin:c.o,direction:[xyz[1]-10-c.o[0],xyz[0]-5-c.o[1],xyz[2]-c.o[2]],angularSigma:.0001,readyAt:t+.01,provenance:'input_ray'})):[];
  tr.push({t,readyAt,players,candidates});
 }
 return tr.report();
}
const good=run(),bad=run(true);
assert.equal(good.counts.candidates,1,JSON.stringify(good));
assert.equal(good.events[0].confirmed,false);
assert.equal(bad.counts.candidates,0);
console.log('Live serve cues: outgoing flight + causal player preparation, future context rejected');
