'use strict';
const assert=require('node:assert/strict');
const {camerasForMount}=require('../engine/vision/observability');
const {createContinuousMHT}=require('../engine/vision/neural-physical-mht');
const {anchorFromRow}=require('../engine/vision/net-blind-zone-bridge');
const {cfgFor}=require('../benchmark/source_vision/one_sided_mount_lab');
const {cameras,rays}=require('../benchmark/source_vision/optics_parameter_lab');
const {optics,projectFrame}=require('../benchmark/source_vision/optical_recovery_full');
const api=optics();
for(const side of [-1,1]){
 const rig=camerasForMount(side),cfg=cfgFor(side),sim=cameras(cfg);
 assert.equal(rig.length,4);assert(rig.every(c=>Math.sign(c.o[0])===side));
 assert.equal(rig.filter(c=>c.side===side).length,2);
 for(const c of rig){
  assert.deepEqual(c.o,sim.find(q=>q.id===c.id).o);
  assert.equal(c.o[0],side*(c.side===side?.075:.015));
 }
 const legacy=api.makeSwoosh14(.12,25).map(c=>({...c,position:api.V(side*(.015+(c.s===side?.06:0)),c.position.y,c.position.z)}));
 const ids={'П1':'1:0','П2':'1:1','Л1':'-1:0','Л2':'-1:1'};
 let n=0,stereo=0,anchors=0;
 const t=createContinuousMHT({mountSide:side,neuralWeight:0,embeddingWeight:0,retainStereoSeeds:true});
 const wrong=createContinuousMHT({mountSide:0});
 for(let i=0;i<80;i++){
  const ts=i*.02,p=[5+.1*Math.sin(i/20),10+side*(2+i*.02),1.2];
  const r=projectFrame(api,legacy,p,null,ts).qualified.map(r=>({...r,camera:ids[r.camera],observationId:i+'/'+ids[r.camera],readyAt:ts}));
  const f={t:ts,readyAt:ts,candidates:r};n+=r.length;
  const rr=t.push([f]),bad=wrong.push([f]);
  assert.equal(rr.diagnostics.available,r.length);
  assert.equal(bad.diagnostics.available,0);
  stereo+=rr.diagnostics.stereoPairs;anchors+=+!!anchorFromRow(f,rig);
  assert.equal(anchorFromRow(f),null);
 }
 assert(n>0&&stereo>0&&anchors>0);
}
assert.throws(()=>camerasForMount(2));
assert.throws(()=>camerasForMount(1,0));
console.log('One-sided mount: both mirrored rigs, correct origin validation, legacy rejection, stereo and bridge anchors passed');
