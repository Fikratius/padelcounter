'use strict';
const assert=require('node:assert/strict');
const {createMeasuredFloor}=require('../engine/vision/measured-floor');
const {camerasForMount}=require('../engine/vision/observability');
const {random,motion,pixels}=require('../benchmark/continuous-optical');

// Only the measured ray packets reach the detector. Reference time is
// available to the fixture for corrupting a segment and checking latency.
function replay({side=1,mount=1,hz=50,quantum=.125,source,edit=rs=>rs}={}){
 const flight=motion(side,random(77)),rig=camerasForMount(mount),detector=createMeasuredFloor();
 const outcomes=[],seen=new Set();
 for(let k=0;k/hz<flight.terminal+.25;k++){
  const t=k/hz,readyAt=t+.04;
  const p=source?source(t,flight):flight.at(t);
  const candidates=edit(pixels(rig,p,t,k,quantum),k,t-flight.terminal);
  for(const r of candidates)seen.add(r.observationId);
  const e=detector.push({t,readyAt,candidates});
  if(!e)continue;
  assert(e.readyAt<=readyAt&&e.readyAt>=e.t);
  assert.equal(e.confirmed,false);
  assert.equal(e.scoreEligible,false);
  assert.equal(e.kind,'double_bounce_candidate');
  assert.equal(e.method,'measured_floor_arc');
  for(const b of [e.firstBounce,e.secondBounce]){
   assert.equal(b.confirmed,false);
   assert.equal(b.scoreEligible,false);
   assert(b.observationIds.every(id=>seen.has(id)));
   assert.equal(new Set(b.observationIds).size,b.observationIds.length);
   assert(b.preVelocity[2]<0&&b.postVelocity[2]>0);
  }
  assert(e.arcObservationIds.every(id=>seen.has(id)));
  assert(e.arcMaxResidual<=.065);
  outcomes.push(e);
 }
 const report=detector.report();
 assert.equal(report.confirmedPoints,0);
 assert.equal(report.scoreEligible,false);
 assert.equal(report.counts.doubleBounce,outcomes.length);
 return {outcomes,counts:report.counts,terminal:flight.terminal};
}
function hit(options){
 const {outcomes,terminal}=replay(options);
 assert.equal(outcomes.length,1);
 const e=outcomes[0];
 assert(Math.abs(e.t-terminal)<.015);
 assert(e.readyAt-terminal<.25);
 assert.equal(e.conditionalWinnerSide,options.side??1);
 assert.equal(e.firstBounce.side,-e.conditionalWinnerSide);
 assert.equal(e.secondBounce.side,e.firstBounce.side);
 assert(e.secondBounce.t-e.firstBounce.t>.18);
 return e;
}
for(const mount of [-1,1])for(const side of [-1,1])hit({side,mount});
hit({hz:100}); // High-rate window subsampling.
hit({quantum:1});
hit({edit:(rs,k,d)=>d>-.24&&d<-.2?[]:rs}); // Up to two lost frames.
const mixed=hit({quantum:.5,edit:(rs,k)=>k%4===0?rs.slice(0,1):rs});
assert(mixed.firstBounce.monoFrames>0&&mixed.secondBounce.monoFrames>0);

function abstain(name,options){
 const {outcomes,counts}=replay(options);
 assert.equal(outcomes.length,0,name);
 return counts;
}
const single=abstain('single impact',{edit:(rs,k,d)=>d<-.16?rs:[]});
assert.equal(single.bounces,1);
abstain('free flight',{source:t=>t<.32?[4.7,5,.16+1.3*t-4.905*t*t]:null});
abstain('elevated reversals',{source:(t,f)=>{const p=f.at(t);return p&&[p[0],p[1],p[2]+.14];}});
const gap=abstain('blind segment',{edit:(rs,k,d)=>d>-.28&&d<-.21?[]:rs});
assert.equal(gap.bounces,2); // Two visible valleys do not bridge a blind interval.
abstain('opposing half in between',{edit:(rs,k,d)=>d>-.24&&d<-.20?rs.map(r=>({...r,side:-r.side})):rs});
const incoherent=abstain('unrelated middle trajectory',{edit:(rs,k,d)=>d>-.24&&d<-.20
 ?rs.map(r=>({...r,direction:r.direction.map((x,j)=>j===1?x+.13:x)})):rs});
assert.equal(incoherent.bounces,2);
for(const [name,edit] of Object.entries({
 mono:rs=>rs.slice(0,1),
 repeatedLens:rs=>rs.map(r=>({...r,camera:rs[0].camera})),
 repeatedObservation:rs=>rs.map(r=>({...r,observationId:'same'})),
 sharedBetweenLenses:(rs,k,d)=>d>-.26&&d<-.22?rs.map(r=>({...r,observationId:rs[0].observationId})):rs,
 competingRays:rs=>rs.length?[...rs,{...rs[0],observationId:'extra'}]:[],
 predicted:rs=>rs.map(r=>({...r,predicted:true})),
 wrongSource:rs=>rs.map(r=>({...r,provenance:'tracker'})),
 unavailable:rs=>rs.map(r=>({...r,readyAt:r.readyAt+.2})),
 impossibleDirection:rs=>rs.map(r=>({...r,direction:[NaN,1,1]})),
 interpolated:rs=>rs.map(r=>({...r,interpolated:true})),
 unobserved:rs=>rs.map(r=>({...r,observed:false})),
 // Each local fit sees unique IDs but the second fit reuses the first.
 reusedAcrossImpacts:(rs,k)=>rs.map(r=>({...r,observationId:(k%20)+'/'+r.camera}))
}))abstain(name,{edit});
const detector=createMeasuredFloor();
detector.push({t:1,readyAt:1,candidates:[]});
for(const [t,readyAt] of [[1,1],[.9,1],[2,1.9],[2,NaN]])assert.throws(()=>detector.push({t,readyAt,candidates:[]}),/clock/);
console.log('Measured floor: both mounts and halves, mixed views, quantization, sparse and contradictory evidence, unique IDs and clock guards passed');

// A coarser second impact requires a longer approach to constrain its
// velocity. Neither a manufactured gap nor a single bounce may pass.
{
 const {frames}=require('../engine/vision/optical-fixture');
 const good=createMeasuredFloor(),broken=createMeasuredFloor();
 const truth=[],hits=[],partial=[];
 for(const f of frames({seed:102,mountSide:-1,limit:10,quantum:1,drop:.04},p=>truth.push(p))){
  if(![7,10].includes(truth.length))continue;
  const end=truth.at(-1).t;
  const a=good.push(f),b=broken.push(f.t>end-.28&&f.t<end-.14?{...f,candidates:[]}:f);
  if(a)hits.push(a.t);
  if(b)partial.push(b.t);
 }
 assert.equal(hits.length,2);
 assert(hits.every((t,i)=>Math.abs(t-truth[i?9:6].t)<.015));
 assert.deepEqual(partial,[]);
}
