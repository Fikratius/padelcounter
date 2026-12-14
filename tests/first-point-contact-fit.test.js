'use strict';
const assert=require('node:assert/strict');
const {scan}=require('../benchmark/source_vision/first_point_contact_fit');
const {cameras}=require('../engine/vision/observability');
function synthetic(center,pos,pre,post){
 const rows=[];
 for(let i=-10;i<=10;i++){
  const t=center+i*.02,d=t-center,v=d<0?pre:post;
  const p=pos.map((x,j)=>x+d*v[j]-(j===2?4.905*d*d:0));
  const q=[p[1]-10,p[0]-5,p[2]];
  const rays=cameras.filter(c=>c.side===-1).map(c=>{
   const d=q.map((x,j)=>x-c.o[j]),n=Math.hypot(...d);
   return {camera:c.id,side:c.side,origin:c.o,direction:d.map(x=>x/n),angularSigma:.0005,provenance:'input_ray'};
  });
  rows.push({t,rayEvidence:rays});
 }
 return rows;
}
const floor=synthetic(1.2,[6,4.5,.0325],[2,-12,-6],[1,-8,3]);
const f=scan(floor,1,1.4,'floor');
assert(f.fit);assert(Math.abs(f.fit.t-1.2)<.011);assert(f.fit.trainChi<1);
assert(f.fit.testRms<1);assert.equal(f.confirmed,false);
const net=synthetic(2.2,[6.6,9.9675,.5],[2,12,-2],[0,-.8,-1]);
const n=scan(net,2,2.4,'net');
assert(n.fit);assert(Math.abs(n.fit.t-2.2)<.011);assert(n.fit.testRms<1);
assert.equal(n.scoreEligible,false);
assert.equal(scan(floor.slice(0,4),1,1.4,'floor').fit,null);
console.log('First-point contact models: synthetic floor and net recovery, insufficient support and no score witness passed');
