const assert=require('node:assert/strict'),{trackHypotheses}=require('../engine/vision/mht.js');
const p=(x,z=1)=>({xyz:[x,5,z],sep:.02,score:1,smooth:3});const seq=Array.from({length:8},(_,i)=>({t:i*.04,frame:i,candidates:[p(1+i*.4)]}));
const r=trackHypotheses(seq);assert.ok(r.decisions.length);assert.ok(r.decisions.every(x=>!x.confirmed));assert.ok(r.peak<=8);assert.ok(r.checks<=seq.length*64);
assert.equal(trackHypotheses(seq.map((f,i)=>({...f,candidates:[...f.candidates,p(5+i*.4)]}))).decisions.length,0);
assert.equal(trackHypotheses(seq,{maxCandidates:1}).overflow,0);
assert.equal(trackHypotheses(seq.map(f=>({...f,candidates:[p(1),p(2)]})),{maxCandidates:1}).overflow,8);
assert.throws(()=>trackHypotheses([seq[1],seq[0]]));console.log('8 MHT checks passed');
