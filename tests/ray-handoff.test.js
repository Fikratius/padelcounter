'use strict';
const assert=require('node:assert/strict');
const {fitHandoff}=require('../engine/vision/ray-handoff');
const {cfgFor}=require('../benchmark/source_vision/one_sided_mount_lab');
const {cameras}=require('../benchmark/source_vision/optics_parameter_lab');
const rig=cameras(cfgFor(1));
function make(z=2.2,shift=0){
 const f=(t,s,i)=>{const c=rig.filter(c=>c.side===s)[i%2],p=[10*t,1+(t>0?shift:0),z-4.905*t*t],d=p.map((x,j)=>x-c.o[j]),l=Math.hypot(...d);return {t,rs:[{camera:c.id,side:s,origin:c.o,direction:d.map(x=>x/l),angularSigma:.0005}]};};
 return [Array.from({length:10},(_,i)=>f(-.32+i*.02,-1,i)),Array.from({length:10},(_,i)=>f(.14+i*.02,1,i))];
}
const r=fitHandoff(...make());assert.equal(r.status,'conditional_clear_crossing',JSON.stringify(r));assert.equal(r.confirmed,false);
assert.notEqual(fitHandoff(...make(.55)).status,'conditional_clear_crossing');
assert.notEqual(fitHandoff(...make(2.2,2)).status,'conditional_clear_crossing');
console.log('Bearing handoff: alternating monocular views, low tape and inconsistent identity controls passed');
