const assert=require('node:assert/strict'),{clearanceEnvelope}=require('../engine/vision/occlusion-envelope.js');
const cam={x:0,y:0},ball={x:4,y:0},s={t:1,source:'detected',players:[[1,3],[2,3],[-1,-3],[-2,-3]]};
assert.equal(clearanceEnvelope(cam,ball,1,[s]).status,'conditionally_clear');
assert.equal(clearanceEnvelope(cam,ball,1,[{...s,players:[[1,0],...s.players.slice(1)]}]).status,'unknown');
assert.equal(clearanceEnvelope(cam,ball,1.3,[s]).status,'unknown');
assert.equal(clearanceEnvelope(cam,ball,1,[{...s,source:'interpolated'}]).status,'unknown');
assert.equal(clearanceEnvelope(cam,ball,1,[{...s,players:s.players.slice(0,3)}]).status,'unknown');
assert.equal(clearanceEnvelope(cam,ball,1,[s]).confirmed,false);
console.log('6 occlusion envelope checks passed');
