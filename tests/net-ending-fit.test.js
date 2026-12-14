'use strict';
const assert=require('node:assert/strict');
const {fitNetEnding}=require('../engine/vision/net-ending-fit');
const {camerasForMount}=require('../engine/vision/observability');
function trial(side,kind='net',mono=false){
 const rig=camerasForMount(1).filter(c=>c.side===side);
 const rows=[];
 for(let i=0;i<29;i++){
  const t=i*.02,d=t-.24;
  if(Math.abs(d)<.055)continue;
  let p=[6+.3*d,10+side*(.0325+(d<0?-7*d:kind==='net'?.7*d:-7*d)),.68+(d<0?-.2:-.5)*d-4.905*d*d];
  if(kind==='free')p=[6+.3*d,10+side*(.0325-7*d),.68-.2*d-4.905*d*d];
  if(p[2]<.0325)continue;
  const rs=(mono?[rig[i%2]]:rig).map(c=>({camera:c.id,side:c.side,origin:c.o,direction:[p[1]-10-c.o[0],p[0]-5-c.o[1],p[2]-c.o[2]],angularSigma:.0005}));
  rows.push({t,readyAt:t+.1,rs});
 }
 return fitNetEnding(rows);
}
for(const s of [-1,1]){
 const r=trial(s);assert(r.hypotheses.some(h=>Math.abs(h.t-.24)<.04&&h.conditionalWinnerSide===-s&&!h.scoreEligible),JSON.stringify(r));
 assert.equal(trial(s,'free').hypotheses.length,0);
 const m=trial(s,'net',true);assert(m.hypotheses.some(h=>h.monoFrames>0),JSON.stringify(m));
}
console.log('Net ending fit: both halves, alternating mono, free-flight negative, advisory only passed');
