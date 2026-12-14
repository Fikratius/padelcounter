'use strict';
const assert=require('node:assert/strict');
const {createPoseSwing}=require('../engine/vision/pose-swing');
function test(mode){
 const s=createPoseSwing();
 for(let i=0;i<8;i++){
  const t=i*.04,J=Array.from({length:17},()=>[100,100,.9]);
  J[5]=[90,80,.9];J[6]=[110,80,.9];J[11]=[90,130,.9];J[12]=[110,130,.9];
  J[9]=[90,110,.9];J[10]=[120+(mode==='stationary'?0:i*12),110,.9];
  s.push({t,readyAt:t+.1,samples:[{t,readyAt:mode==='future'?t+1:t+.1,camera:'1:0',tracklet:1,observed:true,joints:J}]});
 }
 return s.report().events;
}
assert.equal(test('moving').length,1);
assert.equal(test('stationary').length,0);
assert.equal(test('future').length,0);
assert.equal(test('moving')[0].confirmed,false);
console.log('Pose swing: sustained motion, stationary racket and future samples passed');
