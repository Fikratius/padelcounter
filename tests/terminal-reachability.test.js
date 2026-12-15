'use strict';
const assert=require('node:assert/strict'),{evaluate}=require('../engine/vision/terminal-reachability');
const low=(s,x=5,v=[0,0,-2])=>({xyz:[x,10+s*.8,.30],velocity:[v[0],s*v[1],v[2]]});
for(const side of [-1,1]){
 const q=evaluate({states:[low(side,5,[0,3,-2])],side});
 assert.equal(q.status,'own_floor_unavoidable_under_bounds');assert.equal(q.conditionalWinnerSide,-side);assert(!q.confirmed&&!q.scoreEligible&&!q.observedFloor);
 assert.notEqual(evaluate({states:[low(side,5,[0,-6,1])],side}).status,'own_floor_unavoidable_under_bounds');
 assert.notEqual(evaluate({states:[low(side,.35,[-8,2,-1])],side}).status,'own_floor_unavoidable_under_bounds');
 const h=low(side);h.xyz[2]=4;h.velocity[2]=4;
 assert.notEqual(evaluate({states:[h],side}).status,'own_floor_unavoidable_under_bounds');
}
console.log('Reachability: both sides, crossing, side-wall and high-ball negatives passed');
