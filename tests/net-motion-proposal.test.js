'use strict';
const assert=require('node:assert/strict'),{createNetMotionProposal}=require('../engine/vision/net-motion-proposal'),{camerasForMount}=require('../engine/vision/observability');
function run(s,mode){
 const r=createNetMotionProposal(),rig=camerasForMount(1);
 for(let i=0;i<16;i++){
  const t=i*.02;let y=10+s*(.95-6*t),side=s;
  if(i>=7){if(mode==='cross'){y=10-s*(.02+6*(t-.14));side=-s;}else y=10+s*(.11+1.5*(t-.14));}
  const p=[5.7,y,.65];
  const candidates=mode==='missing'&&i>=7?[]:rig.filter(c=>c.side===side).map(c=>({camera:c.id,side:c.side,origin:c.o,direction:[p[1]-10-c.o[0],p[0]-5-c.o[1],p[2]-c.o[2]],angularSigma:.0001,observationId:t+'/'+c.id,provenance:'input_ray',readyAt:t+.01}));
  r.push({t,readyAt:t+.05,candidates});
 }
 return r.report();
}
for(const s of [-1,1]){
 const q=run(s,'reverse');assert.equal(q.events.length,1);assert.equal(q.events[0].winnerSide,null);assert.equal(q.events[0].scoreEligible,false);
 assert.equal(run(s,'cross').events.length,0);assert.equal(run(s,'missing').events.length,0);
}
console.log('net motion advisory: reverse, crossing and blind negative controls passed');
