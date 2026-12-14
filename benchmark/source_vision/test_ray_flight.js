'use strict';
const assert=require('node:assert/strict');
const {createRayFlightTracker}=require('../../engine/vision/ray-flight');
const truth=t=>[5+2*t,14+6*t,1.3+2*t-4.905*t*t];
const ray=(p,i)=>{const origin=[-.045,i===0?-.15:.15,.76],opt=[p[1]-10,p[0]-5,p[2]];return {camera:'1:'+i,side:1,origin,direction:opt.map((x,j)=>x-origin[j]),angularSigma:.0001};};
function frame(t,n=2,p=truth(t)){return {t,rayEvidence:Array.from({length:n},(_,i)=>ray(p,i))};}
let tr=createRayFlightTracker(),o=tr.step(frame(0,1));assert.equal(o.status,'uninitialized');
o=tr.step(frame(.01));assert.equal(o.status,'seeding');
o=tr.step(frame(.02));assert.equal(o.status,'stereo');const id=o.trackId;
for(let i=3;i<15;i++){o=tr.step(frame(i/100));assert.equal(o.trackId,id);}
const last=o;
for(let i=15;i<23;i++){o=tr.step(frame(i/100,1));assert.equal(o.status,'mono');assert.equal(o.trackId,id);assert(!o.observed&&!o.confirmed&&o.rayObserved);assert(o.depthSigma>0);assert(Math.hypot(...o.xyz.map((x,j)=>x-truth(i/100)[j]))<.03);}
o=tr.step(frame(.23));assert.equal(o.trackId,id);assert.equal(o.status,'stereo');
o=tr.step(frame(.24,1,[2,14,2]));assert.equal(o.status,'coast');assert(!o.rayObserved);
o=tr.step(frame(.25,0));assert.equal(o.status,'coast');assert(!o.observed);
for(let i=26;i<45;i++)o=tr.step(frame(i/100,1));assert(!o.xyz,'must expire without stereo');
tr=createRayFlightTracker();tr.step(frame(0));tr.step(frame(.01));o=tr.step(frame(.02));const s=o.trackId;
o=tr.step(frame(.03,2,[8,14,2]));assert.equal(o.status,'seeding');assert(!o.xyz);
o=tr.step(frame(.04,2,[8,14.06,2]));assert.equal(o.status,'stereo');assert.notEqual(o.trackId,s);
console.log('ray-flight mono, ambiguity, expiration, reacquisition and no-witness tests passed');

const {predict}=require('../../engine/vision/ray-flight');
const initial={x:[5,14,1,1,2,3],P:Array.from({length:6},(_,i)=>Array.from({length:6},(_,j)=>i===j?.01:0))};
const a=predict(initial,.12,3);let b=initial;for(let i=0;i<12;i++)b=predict(b,.01,3);
assert(a.P.every((row,i)=>row.every((v,j)=>Math.abs(v-b.P[i][j])<1e-10)));
assert(a.x.every((v,i)=>Math.abs(v-b.x[i])<1e-10));
console.log('continuous noise invariant under timestep subdivision');

// The optional engine integration cannot change score or referee contacts.
const {runSwoosh}=require('../../engine/index');
const cams=[0,1].map(i=>({id:'1:'+i,s:1,position:{x:-.045,y:i===0?-.15:.15,z:.76},angularSigma:.0001}));
const frames=Array.from({length:35},(_,i)=>{const t=i/100;return {t,observations:frame(t,i>=15&&i<23?1:2).rayEvidence.map(r=>({id:r.camera,u:100,v:100,d:r.direction}))};});
const optics={ray:(_,o)=>({x:o.d[0],y:o.d[1],z:o.d[2]}),judge:()=>({}),stereo:()=>[]};
const plain=runSwoosh({frames,cameras:cams,optics}),enhanced=runSwoosh({frames,cameras:cams,optics,rayContinuity:true});
assert(enhanced.rayFlight.some(x=>x.status==='mono'));
for(const k of ['mht','contacts','fip','acceptedWitnesses','replay'])assert.deepEqual(enhanced[k],plain[k],k);
assert(enhanced.rayFlight.every(x=>x.confirmed===false));
assert.equal(plain.rayFlight,undefined);
console.log('optional engine integration leaves FIP, contacts and existing optical replay unchanged');
