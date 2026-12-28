'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const {createAudit,depthBound,observedContext,depthProbe} = require('./net-audit');
const {camerasForMount} = require('../../engine/vision/observability');
const {frames} = require('../../engine/vision/optical-fixture');
const {uniqueStereo} = require('../../engine/vision/ray-flight');

const header = {schema:'swoosh-rays-v1',matchId:'audit',clockId:'sim',fps:50,
  mountSide:1,firstServerSide:-1,start:0};

test('mirror reproduces an actual simulated point without admitting reference data',()=>{
  const audit = createAudit(header);
  for (const f of frames({limit:1,seed:173,quantum:.5})) audit.push(f);
  const out = audit.finish();
  assert.equal(out.scoreEligible,false);
  assert.equal(out.estimates,1);
  assert.equal(out.flow.estimates,1);
  assert.equal(out.flow.doubleBounceEstimates,1);
  assert.equal(out.measured.lateRays,0);
  assert.ok(out.uniqueStereo.accepted>0);
  assert.ok(out.uniqueStereo.maxDepthM<=out.uniqueStereo.upperBoundM);
});

test('actual optical firewall still rejects labels',()=>{
  const audit = createAudit(header);
  assert.throws(()=>audit.push({t:0,readyAt:0,candidates:[],winner:1}),/Unexpected fields/);
  assert.throws(()=>audit.finish(), /No camera observations/);
});

test('short baseline constrains the direct depth, keeping uncertain pairs out',()=>{
  const cameras = camerasForMount(1).filter(c=>c.side===1);
  const candidates = cameras.map(c=>({
    camera:c.id,side:c.side,origin:c.o,
    direction:[8-c.o[0],-c.o[1],1-c.o[2]],angularSigma:.000914,
    observationId:c.id,provenance:'input_ray',readyAt:.1
  }));
  assert.equal(uniqueStereo(candidates),null);
  assert.ok(depthBound(candidates)+.18<6.65);
  const audit = createAudit(header);
  audit.push({t:0,readyAt:.1,candidates});
  const out = audit.finish();
  assert.equal(out.measured.pairs,1);
  assert.equal(out.uniqueStereo.accepted,0);
  assert.equal(out.estimates,0);
});

test('shadow retains only the original observed sample, through 240 ms',()=>{
  const context = observedContext();
  const p = {t:10,readyAt:10.2,players:[1,1,-1,-1].map(side=>({observed:true,side}))};
  assert.equal(context(p,10,10.2),p);
  assert.equal(context(null,10.24,10.44),p);
  assert.equal(p.t,10);
  assert.equal(p.readyAt,10.2);
  assert.equal(context(null,10.26,10.46),null);
  for (const invalid of [
    {...p,players:p.players.slice(0,3)},
    {...p,players:p.players.map(q=>({...q,observed:false}))},
    {...p,readyAt:10.5}
  ]) {
    context(p,10,10.2);
    context(invalid,10.02,10.22);
    assert.equal(context(null,10.04,10.24),null);
  }
});

test('withheld stereo pair checks multi-frame depth at the actual availability time',()=>{
  const cameras = camerasForMount(1).filter(c=>c.side===1);
  function run({outlier=0,lag=.2,skip=false}={}) {
    const probe = depthProbe();
    for (let i=0; i<=8; i++) {
      const dt = (i-4)/50, t = 2+dt;
      const xyz = [7-10*dt,2*dt+(i===4?outlier:0),1+2*dt-4.905*dt**2];
      const pair = cameras.map(c=>({camera:c.id,origin:c.o,side:c.side,angularSigma:.000914,
        direction:xyz.map((x,j)=>x-c.o[j])}));
      if (i===4 && !outlier) assert.equal(uniqueStereo(pair),null);
      probe.push(t,t+lag,skip && i===4?[]:pair);
      if (i<8) assert.equal(probe.counts.consistent,0);
    }
    return probe.counts;
  }
  const clean = run();
  assert.equal(clean.maxDepthM,7);
  assert.equal(clean.lowInward,1);
  assert.equal(clean.withoutSinglePairFix,1);
  assert.equal(clean.scoreEligible,false);
  const bad = run({outlier:.2});
  assert.equal(bad.precise,1);
  assert.equal(bad.consistent,0);
  assert.equal(run({lag:.44}).late,1);
  assert.equal(run({skip:true}).windows,0);
});
