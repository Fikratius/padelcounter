'use strict';
const assert=require('node:assert/strict'),{createIMMFlightTracker,branches}=require('../../engine/vision/imm-flight');
const P=Array.from({length:6},(_,i)=>Array.from({length:6},(_,j)=>i===j?.01:0));
const s=(x)=>({x,P,logWeight:0,mode:'flight',event:null});
for(const [kind,x] of [['floor',[5,14,.08,0,3,-5]],['glass',[9.92,17,1,5,0,0]],['net',[5,9.95,.65,0,6,0]]]){
 const b=branches(s(x),.02,.2,3);
 assert(b.some(q=>q.mode===kind&&q.event.confirmed===false),kind);
 assert(b.some(q=>q.mode==='flight'));
}
assert(!branches(s([5,9.95,1.5,0,6,0]),.02,.2,3).some(q=>q.mode==='net'));
assert(!branches(s([5,14,1,0,3,0]),.02,.2,3).some(q=>q.mode==='racket'));
assert(branches(s([5,14,1,0,3,0]),.02,.2,3,{observed:true,t:.2,xyz:[5,14,1]}).some(q=>q.mode==='racket'));
const tr=createIMMFlightTracker();
assert.equal(tr.step({t:0,rayEvidence:[]}).status,'uninitialized');
const {runSwoosh}=require('../../engine/index');
const plain=runSwoosh(),multi=runSwoosh({immContinuity:true});
for(const k of ['mht','contacts','fip','acceptedWitnesses','replay'])assert.deepEqual(plain[k],multi[k]);
console.log('IMM surface branches, clear net, independent racket context and score isolation passed');

// Isolated physics test: exact rays using original optical centers, but
// bypassing FOV/size/occlusion. This is not a camera coverage test.
const {pair}=require('../../research/optics-lab/asymmetric'),{originalConfig}=require('./virtual_four');
const {createRayFlightTracker}=require('../../engine/vision/ray-flight');
const cams=pair(originalConfig,1);
function rays(p,n=2){const opt=[p[1]-10,p[0]-5,p[2]];return cams.slice(0,n).map(c=>{const origin=[c.position.x,c.position.y,c.position.z];return {camera:c.id,side:c.s,origin,direction:opt.map((v,i)=>v-origin[i]),angularSigma:.0001};});}
const pos=t=>{const d=t-.25;return [5,19.9675+(d<0?6:-4.2)*d,1.3+.5*d-4.905*d*d];};
let found=false,accurate=0;const mm=createIMMFlightTracker(),ff=createRayFlightTracker();let baseAccurate=0;const ids=new Set();
for(let i=0;i<=60;i++){
 const t=i/120,p=pos(t),f={t,rayEvidence:rays(p,Math.abs(t-.25)<.04?1:2)},a=mm.step(f),b=ff.step(f);
 if(a.eventHypothesis?.kind==='glass')found=true;
 if(a.xyz){ids.add(a.trackId);if(Math.hypot(...a.xyz.map((x,j)=>x-p[j]))<=.25)accurate++;}
 if(b.xyz&&Math.hypot(...b.xyz.map((x,j)=>x-p[j]))<=.25)baseAccurate++;
 assert(!a.confirmed);
}
assert(found,'glass branch must survive and receive post-impact evidence');
assert(accurate>=baseAccurate);
console.log('IMM_GLASS_ISOLATED '+JSON.stringify({accurate,baseAccurate,frames:61,tracks:ids.size,found,limitations:'Exact rays bypass visibility and pixel noise; physics-only test'}));
