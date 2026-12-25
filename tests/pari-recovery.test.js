'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {tmpdir}=require('node:os');
const {execFileSync}=require('node:child_process');
const {replay}=require('../benchmark/twin/replay');
const {recoverAt,auditTrajectoryGaps}=require('../benchmark/twin/recover-depth');

function flight(side,offset=0){
  return Array.from({length:9},(_,i)=>{
    const dt=i/50,t=offset+dt,readyAt=t+.2;
    const d=3.7-10*dt,z=1.5+dt-4.905*dt**2;
    const rays=[-.06,.06].map((x,j)=>{
      const origin=[.015,x,.76],delta=[side*d-.015,.3+dt-x,z-.76];
      return {origin,camera:side+':'+j,side,observationId:i+'/'+j,readyAt,capturedAt:t,
        angularSigma:.0015,provenance:'input_ray',direction:delta.map(x=>x/Math.hypot(...delta))};
    });
    if(i>=7)rays.pop();
    return {t,readyAt,d:i<7?d:null,z:i<7?z:null,side,
      rayEvidence:rays,ids:rays.map(r=>r.observationId)};
  });
}

for(const side of [-1,1])test('one-sided support with a measured terminal bearing, side '+side,()=>{
  const rows=flight(side,1e4);
  const copy=structuredClone(rows);
  const report=auditTrajectoryGaps(rows);
  assert.equal(report.linear,0);
  assert.equal(report.additional,2);
  assert.equal(report.combined,2);
  for(const [i,e] of report.estimates.entries()){
    assert.ok(Math.abs(e.estimatedDepth-(2.3-.2*i))<1e-5);
    assert.equal(e.readyAt,rows.at(-1).readyAt);
    assert.equal(e.anchored,false);
    assert.equal(e.confirmed,false);
    assert.equal(e.observed,false);
    assert.equal(e.scoreEligible,false);
    assert.equal(e.xyz[1]>10,side>0);
    assert.equal(e.observedRayIds.length,1);
    assert(!e.supportRayIds.includes(e.observedRayIds[0]));
  }
  assert.deepEqual(rows,copy);
  assert.equal(auditTrajectoryGaps(rows.slice(0,-1)).estimates.at(-1).readyAt,rows.at(-2).readyAt);
});

test('empty ticks, conflicting rays, time gaps and invalid support stay unresolved',()=>{
  for(const tamper of [
    p=>p.rayEvidence.splice(0),
    p=>p.rayEvidence[0].predicted=true,
    p=>p.rayEvidence[0].direction=[0,1,0],
    p=>p.rayEvidence[0].observationId='6/0',
    p=>p.rayEvidence[0].capturedAt=p.t+.1,
    p=>p.rayEvidence[0].readyAt=p.readyAt+.01,
    p=>p.side=-p.side,
    p=>p.t+=.12
  ]){
    const rows=flight(1);
    tamper(rows.at(-1));
    assert.notEqual(recoverAt(rows,8).status,'supported');
  }
  const rows=flight(-1);
  const recoveryFrames=[...rows.slice(0,7),{t:.13},...rows.slice(7)];
  assert.equal(auditTrajectoryGaps(rows,{recoveryFrames}).additional,0);
  assert.equal(auditTrajectoryGaps(rows.slice(3)).additional,0);
  assert.equal(auditTrajectoryGaps([]).additional,0);
});

test('frozen observations add depth hints only and never repair an unresolved score',()=>{
  const root=fs.mkdtempSync(path.join(tmpdir(),'twin-recovery-'));
  try{
    const archive=path.resolve(__dirname,'../benchmark/twin/results/frozen-28/observations.tar.gz');
    execFileSync('tar',['-xzf',archive,'-C',root]);
    const score=validateDepth=>replay(path.join(root,'game28'),path.join(root,'game28-tracks.jsonl'),
      0,path.join(root,'game28-feet.json'),{nearTeam:0,departures:true,allowMonoNet:true,
        calibrationFile:path.join(root,'calibration.json'),validateDepth});
    const ordinary=score(false);
    const {depthRecovery,...enhanced}=score(true);
    assert.deepEqual(ordinary,enhanced);
    assert.equal(ordinary.ordinaryPointCount,0);
    assert.equal(ordinary.estimatedScore.pointCount,0);
    assert.equal(ordinary.complete,false);
    assert.equal(depthRecovery.scoreEligible,false);
    assert.equal(depthRecovery.linear,ordinary.diagnostics.monoDepthAudit.estimated);
    assert.equal(depthRecovery.measuredDepth,ordinary.diagnostics.depthAudit.validDepth);
    assert(depthRecovery.additional>0);
    assert(depthRecovery.validation.additional.n>0);
    assert(depthRecovery.validation.additional.mae<.15);
    assert(depthRecovery.gaps.some(g=>g.seconds>5));
    const linear=new Set(ordinary.diagnostics.monoDepthAudit.estimates.map(p=>p.t));
    for(const e of depthRecovery.estimates){
      assert(!linear.has(e.t));
      assert(e.t<=e.readyAt&&e.readyAt<=ordinary.end);
      assert.equal(e.scoreEligible,false);
      assert(e.supportRayIds.every(id=>!e.observedRayIds.includes(id)));
      assert(!depthRecovery.gaps.some(g=>e.t>g.from&&e.t<g.to));
    }
  }finally{fs.rmSync(root,{force:true,recursive:true});}
});
