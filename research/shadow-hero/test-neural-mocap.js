const assert=require("node:assert/strict"),N=require("./neural-mocap.js"),B=require("./human-benchmark.js"),F=require("./neural-optics.js"),model=require("./neural-mocap-weights.json");
const x=Array(96).fill(0),p=N.predict(model,x);assert.equal(p.length,16);assert.equal(p[0],0);assert.ok(p.every(Number.isFinite));
assert.throws(()=>N.predict(model,[0]));assert.throws(()=>N.parse("invalid"));
assert.throws(()=>F.validateProfile({legLengthM:.8,source:"unverified"}));assert.equal(F.estimate([],{legLengthM:.8,source:"virtual-calibration"},model).status,"unavailable");
const r=Array.from({length:3},(_,i)=>({t:i/30,observations:B.observe(B.reference(1,5,0,i),1,0,0,()=>.5,B.cameras())}));
const f=F.estimate(r,{legLengthM:.8,source:"virtual-calibration"},model);assert.equal(f.status,"experimental");assert.equal(f.coachingAllowed,false);assert.ok(Object.values(f.neural).every(j=>!j.metricValidated&&j.xyz.every(Number.isFinite)));
r[1].observations.pelvis=[];assert.equal(F.estimate(r,{legLengthM:.8,source:"virtual-calibration"},model).reason,"root-stereo");
console.log("Neural prior checks passed: finite prediction, calibrated profile, optical fusion and abstention");