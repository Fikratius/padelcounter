'use strict';
const assert=require('node:assert/strict'),{surfaceEvidence}=require('../benchmark/source_vision/events');
function make(xyz){return xyz.map((p,i)=>({p:{t:i*.04,readyAt:i*.04+.15,xyz:p},source:{frame:i,gopro_frame:i,sep:.02,clockResidual:.002,angle:.08}}));}
let q=make([[5,8,.35],[5,8.2,.04],[5,8.4,.28]]);
assert.equal(surfaceEvidence(q)[0]?.kind,'floor');assert.equal(surfaceEvidence(q)[0]?.confirmed,false);
assert.equal(surfaceEvidence(make([[5,9.5,.8],[5,9.9,.7],[5,9.6,.6]]))[0]?.kind,'net');
assert.equal(surfaceEvidence(make([[.5,8,1],[.08,8.1,1],[.4,8.2,1]]))[0]?.kind,'wall_or_fence');
q[1].source.sep=.12;assert.equal(surfaceEvidence(q).length,0);
q=make([[5,8,.35],[5,8.2,.04],[5,8.4,.28]]);q[2].p.t=.2;assert.equal(surfaceEvidence(q).length,0);
q=make([[5,8,.35],[5,8.2,.04],[5,8.4,.28]]);q[1].source.gopro_frame=0;assert.equal(surfaceEvidence(q).length,0);
console.log('Source surface evidence: 7 checks passed; no FIP verification');
