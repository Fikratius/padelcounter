const assert=require('node:assert/strict'),{createMHT,trackHypothesesV2}=require('../engine/vision/mht-v2');
const p=(x,y=5,z=1)=>({xyz:[x,y,z],sep:.02,score:1,smooth:3});
const seq=Array.from({length:20},(_,i)=>({t:i*.02,frame:i,candidates:[p(1+i*.2)]}));
const r=trackHypothesesV2(seq);assert.ok(r.decisions.length);assert.ok(r.decisions.every(x=>!x.confirmed&&x.readyAt-x.t>=.06-1e-9));assert.ok(r.peak<=8&&r.retained<=96&&r.checks<=64*seq.length);
assert.equal(trackHypothesesV2(seq.map((f,i)=>({...f,candidates:[...f.candidates,p(5+i*.2)]}))).decisions.length,0);
const m=createMHT();for(let i=0;i<10000;i++){m.step({t:i*.02,frame:i,candidates:[p(2+Math.sin(i*.05))]});assert.ok(m.stats().retained<=96);}
assert.throws(()=>m.step({t:0,candidates:[]}));
assert.equal(trackHypothesesV2([{t:0,candidates:Array(9).fill(p(1))}]).overflow,1);
const bounce=Array.from({length:10},(_,i)=>({t:i*.04,frame:i,candidates:[p(2+i*.08,5,.05+Math.abs(i-3)*.17)]}));const b=trackHypothesesV2(bounce);assert.ok(b.modes.floor>0);
console.log('MHT V2 regression checks passed');
