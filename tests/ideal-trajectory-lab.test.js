'use strict';
const assert=require('node:assert/strict');
const {fixture,runCase,ruleControl}=require('../benchmark/source_vision/ideal_trajectory_lab');
const {scan,conditional}=require('../benchmark/source_vision/ideal_contact_fit_ab');
const {optics}=require('../benchmark/source_vision/optical_recovery_full');
for(const name of ['net','wall','double','contra']){
 const f=fixture(name);
 for(const k of f.knots)assert(Math.hypot(...f.xyz(k.t).map((x,j)=>x-k.p[j]))<1e-8);
 assert.equal(ruleControl(f).winnerSide,f.winner);
 const points=Array.from({length:Math.round(f.duration*50)+1},(_,i)=>({t:i/50,xyz:f.xyz(i/50),readyAt:i/50}));
 const events=scan(points,f.people);
 assert(events.every(e=>e.confirmed===false));
 assert.equal(conditional(events).winnerSide,f.winner);
 assert.equal(conditional(events.filter(e=>e.kind!=='possible_racket_candidate')).winnerSide,null);
}
const api=optics(),q=runCase(fixture('net'),api,api.makeSwoosh14(.12,25),50);
assert(q.modes.qualified.admitted>0);
assert.equal(q.modes.qualified.admitted,q.modes.qualified.candidateCount);
assert(q.modes.qualified.any<q.frames);
assert(q.modes.qualified.mht.count>0);
assert(q.modes.qualified.direct.within25cm>0);
console.log('Ideal trajectory lab: four independent trajectory controls, counterfactual rules, no missing-contact award, real camera ID mapping passed');
