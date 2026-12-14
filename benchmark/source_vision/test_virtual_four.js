'use strict';
const assert=require('node:assert/strict'),{arcs,flight,synthetic,replay}=require('./virtual_four'),{cfg}=require('../../research/optics-lab/asymmetric');
for(const kind of ['floor','net','wall_or_fence','flythrough']){
 const p=synthetic(kind,120).map((r,frame)=>({t:r.t,xyz:r.xyz,frame}));
 const e=arcs(p);
 if(kind==='flythrough')assert.equal(e.length,0);else assert(e.some(q=>q.kind===kind&&Math.abs(q.t-.25)<.03),kind);
 assert(e.every(q=>q.confirmed===false));
}
const c=require('./virtual_four').originalConfig;
const p=synthetic('net',120);const r=replay(p,c,0,()=>true,'ideal');assert.equal(r.stereo,0);assert.equal(r.rawContacts.length,0);
console.log('virtual four contact and empty-ray controls passed');
