'use strict';
const assert=require('node:assert/strict');
const {fitMonoFlight}=require('../engine/vision/mono-flight-support');
const {camerasForMount}=require('../engine/vision/observability');
const c=camerasForMount(1).find(q=>q.side===-1);
function sample({noise=0,broken=false,short=false}={}){
 const rows=[];
 for(let i=0;i<=(short?7:24);i++){
  if(broken&&i>=9&&i<=15)continue;
  const t=i*.02,p=[5.7+.8*t,4+5*t,2+1.5*t-4.905*t*t];
  rows.push({t,readyAt:t+.05,rs:[{camera:c.id,side:c.side,origin:c.o,direction:[p[1]-10-c.o[0],p[0]-5-c.o[1]+noise*Math.sin(i*2.7),p[2]-c.o[2]+noise*Math.cos(i*1.7)],angularSigma:.0001,observationId:'r'+i,provenance:'input_ray',readyAt:t+.01}]});
 }
 return rows;
}
const a=fitMonoFlight(sample());
console.log(JSON.stringify(a));
assert.equal(a.status,'flight_hypothesis');
assert.equal(a.observed,false);assert.equal(a.scoreEligible,false);
assert(Math.hypot(...a.last.map((v,i)=>v-[5.7+.8*.48,4+5*.48,2+1.5*.48-4.905*.48*.48][i]))<.02);
assert.notEqual(fitMonoFlight(sample({broken:true})).status,'flight_hypothesis');
assert.notEqual(fitMonoFlight(sample({short:true})).status,'flight_hypothesis');
assert.notEqual(fitMonoFlight(sample({noise:.08})).status,'flight_hypothesis');
console.log('Single-view gravity depth fit, insufficient duration, discontinuity and contradictory bearings passed');
