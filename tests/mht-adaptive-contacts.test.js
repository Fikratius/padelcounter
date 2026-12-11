'use strict';
const assert=require('node:assert/strict');
const {contactCandidates}=require('../engine/vision/contact-candidates');
const p=(t,xyz)=>({t,readyAt:t+.06,xyz});
const cases=[['ground_candidate',[[5,8,.35],[5,8.2,.04],[5,8.4,.28]]],['net_candidate',[[5,9.5,.8],[5,9.9,.7],[5,9.6,.6]]],['wall_or_fence_candidate',[[.5,8,1],[.08,8.1,1],[.4,8.2,1]]],['possible_racket_candidate',[[5,7,1],[5,7.4,1],[5,6.9,1]]],[null,[[5,7,1],[5,7.2,1],[5,7.4,1]]]];
for(const [kind,xyz] of cases){const r=contactCandidates(xyz.map((v,i)=>p(i*.04,v)));assert.equal(r[0]?.kind??null,kind);assert.ok(r.every(e=>!e.confirmed&&e.readyAt>=.14-1e-9));}
assert.equal(contactCandidates([p(0,[5,8,.35]),p(.04,[5,8.2,.04]),p(.3,[5,8.4,.28])]).length,0);
const {trackHypothesesV2}=require('../engine/vision/mht-adaptive');
const seq=Array.from({length:25},(_,i)=>({t:i*.02,frame:i,candidates:i>=8&&i<13?[]:[{xyz:[4,4+i*.1,1],sep:.02,score:.95,smooth:3}]}));
const q=trackHypothesesV2(seq),b=require('../engine/vision/mht-v2').trackHypothesesV2(seq);
assert.equal(b.decisions.length,6);assert.equal(q.decisions.length,6);
assert.ok(q.peak<=8&&q.retained<=96&&q.decisions.every(p=>!p.confirmed));
console.log('6 contact cases and adaptive budget check passed');
