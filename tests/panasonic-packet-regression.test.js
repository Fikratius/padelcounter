// Regression checks for the research packet generator and CommonJS replay.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const root=path.resolve(__dirname,'..');
const source=fs.readFileSync(path.join(root,'research/padelvic-pilot/real11/core.js'),'utf8');
const harness=`const V=(x,y,z)=>({x,y,z}),W=1280,H=800;
const makeCameras=()=>[-1,1].flatMap(s=>[-1,1].map(y=>({id:s+':'+y,s,position:V(-s*.045,y*.11,.76)})));
const observe=(c,q,people)=>({ok:q.z>=0,q:{u:.5,v:.5}});`;
const packets=new Function(harness+source+';return packets11;')();
const result=packets({tracks:[0,1,2].map(frame=>({frame,xyz:[5,15,1]})),positions:{0:Array(16).fill(1),2:Array(16).fill(NaN)}},{rate:50,startframe:0,endframe:3});
assert.deepEqual(result.frames.map(f=>f.observations.length),[2,0,0,0]);
assert.deepEqual(result.diagnosticFrames.map(f=>f.hypotheticalObservations.length),[0,2,2,0]);
assert.equal(result.unknownOcclusionObservations,4);
assert.ok(result.diagnosticFrames.flatMap(f=>f.hypotheticalObservations).every(o=>o.occlusion==='unknown'));
const {makeOpticalReplay}=require('../engine/integration/optical-replay.js');
const replay=makeOpticalReplay({frames:[],cameras:[],optics:{judge:()=>({decision:null}),stereo:()=>[],ray:()=>null},core:{createTracker:()=>({step:()=>null})},contextSamples:[{t:0,rallyActive:false},{t:.8,behindServiceLine:true,receiverDiagonal:true,underhandPrep:true,side:-1,playerId:'A1'},{t:1,side:-1,playerId:'A1',racketContact:true}]});
assert.equal(replay.contextual.length,1);
assert.equal(replay.annotations[0].readyAt,1);
assert.equal(replay.events.length,0);
console.log('Packet isolation and contextual replay regression checks passed');

// Monocular evidence must not be promoted to observed 3D.
const {trackOpticalFrames}=require('../engine/integration/optical-replay.js');
const {triangulate,createTracker}=require('../engine/vision/tracker.js');
const cams=[{id:'a',s:1,position:{x:0,y:-.06,z:.76}},{id:'b',s:1,position:{x:0,y:.06,z:.76}}];
const obs=id=>({id,u:640,v:400});
const tracked=trackOpticalFrames([{t:0,observations:[obs('a')]},{t:.04,observations:[obs('a'),obs('b')]},{t:.08,observations:[{...obs('a'),occlusion:'unknown'}]},{t:.12,observations:[]}],cams,{triangulate,createTracker,ray:c=>({x:3,y:-c.position.y,z:.24})});
assert.deepEqual(tracked.map(x=>x.evidenceMode),['mono','stereo','none','none']);
assert.deepEqual(tracked.map(x=>x.observed),[false,true,false,false]);
assert.deepEqual(tracked.map(x=>x.rayEvidence.length),[1,2,0,0]);
console.log('Monocular evidence regression passed');
