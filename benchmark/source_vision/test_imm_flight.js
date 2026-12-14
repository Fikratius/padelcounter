'use strict';
const assert=require('node:assert/strict'),{createIMMFlightTracker,branches}=require('../../engine/vision/imm-flight');
const P=Array.from({length:6},(_,i)=>Array.from({length:6},(_,j)=>i===j?.01:0));
const s=(x)=>({x,P,logWeight:0,mode:'flight',event:null});
for(const [kind,x] of [['floor',[5,14,.08,0,3,-5]],['glass',[9.92,15,1,5,0,0]],['net',[5,9.95,.65,0,6,0]]]){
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
