'use strict';
const assert=require('node:assert/strict'),{run}=require('../engine/vision/neural-physical-mht'),{cameras,project}=require('../engine/vision/observability');
const fixture=(t,stereo=true)=>({t,candidates:stereo?cameras.filter(c=>c.side===1).map(c=>{const p=[5+.2*t,13+2*t,1.3+.3*t-4.905*t*t],g=project(c,p);return {camera:c.id,side:c.side,origin:c.o,direction:g.vec,angularSigma:.0001,observationId:t+'/'+c.id,readyAt:t+.55,provenance:'input_ray'};}):[]});
const fs=[fixture(0),fixture(.02,false),fixture(.04)];
const a=run(fs,{asOf:.59,neuralWeight:0,embeddingWeight:0}),b=run(fs,{asOf:.59,neuralWeight:0,embeddingWeight:0,retainStereoSeeds:true,offlineRevisions:true});
assert.equal(a.rows[2].selected,null);assert(b.rows[2].selected);assert(b.diagnostics.retainedStereoSeedStarts>0);
assert.equal(b.rows[1].selected,null);assert(b.rows.every(r=>!r.confirmed&&!r.scoreEligible));
const far=run([fixture(0),fixture(.02,false),fixture(.12)],{asOf:.67,retainStereoSeeds:true});assert.equal(far.rows[2].selected,null);
const future=run(fs,{asOf:.56,retainStereoSeeds:true,offlineRevisions:true});assert(future.rows.every(r=>!r.selected));
assert.equal(a.revisions.length,0);assert(b.revisions.some(r=>r.t===0&&!r.newMeasurement&&!r.scoreEligible));
assert.equal(cameras.length,4);for(const side of [-1,1]){const pair=cameras.filter(c=>c.side===side);assert.equal(pair.length,2);assert(Math.abs(Math.hypot(...pair[0].o.map((v,i)=>v-pair[1].o[i]))-.12)<1e-8);for(const c of pair){assert.equal(c.o[2],.76);assert(Math.abs(c.o[0]+side*.045)<1e-8);assert(Math.abs(Math.abs(c.o[1])-.06)<1e-8);assert(Math.abs(c.f[0]-side*Math.cos(25*Math.PI/180))<1e-8);assert(Math.abs(Math.abs(c.f[1])-Math.sin(25*Math.PI/180))<1e-8);}}
assert(b.paths.every(p=>p.path.every(f=>f.ids.every(id=>fs.find(q=>q.t===f.t).candidates.some(r=>r.observationId===id)))));
console.log('Net-centre interrupted stereo seed tests passed');
