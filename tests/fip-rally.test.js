const assert=require('node:assert/strict'),{judgeRally}=require('../engine/rally/fip-rally.js');
const run=(seq,opts={})=>judgeRally({lastHitter:-1,ballId:'b',coverageComplete:true,outsideAuthorized:false,...opts,events:seq.map((e,i)=>({t:i+1,confirmed:true,ballId:'b',...e}))});
const e=(kind,side,extra={})=>({kind,side,...extra});
const cases=[
 [[e('net_ball'),e('ground',-1)],1],
 [[e('net_ball'),e('ground',1)],null],
 [[e('wall',1)],1],
 [[e('ground',1),e('wall',1)],null],
 [[e('wall',-1),e('ground',1)],null],
 [[e('fence',-1)],1],
 [[e('ground',1),e('ground',1)],-1],
 [[e('ground',1),e('ground',-1)],-1],
 [[e('cross_net',1),e('racket',1,{legalContact:true}),e('ground',1)],-1],
 [[e('player_net_contact',1)],-1],
 [[e('body_contact',-1)],1],
 [[e('ground',1),e('exit',1,{route:'end'})],-1],
 [[e('ground',1),e('exit',1,{route:'door'})],-1],
 [[e('ground',1),e('mesh_trapped',1)],-1],
 [[e('ground',1),e('wall_top_trapped',1)],-1],
 [[e('racket',-1,{legalContact:true})],1],
 [[e('ground',1),e('fence',1)],null],
 [[e('net_ball'),e('wall',1)],1]
];
for(const [seq,winner] of cases){const r=run(seq);assert.equal(r.winnerSide,winner);assert.equal(r.status,winner===null?'live':'terminal');}
assert.equal(run([e('ground',1),e('exit',1,{route:'door'})],{outsideAuthorized:true}).status,'live');
assert.equal(run([e('ground',1),e('exit',1,{route:'door'})],{outsideAuthorized:null}).status,'review');
assert.equal(run([e('ground',-1,{confirmed:false})]).status,'review');
assert.equal(run([e('ground',-1,{ballId:'other'})]).status,'review');
assert.equal(run([e('ground',-1)],{coverageComplete:false}).status,'review');
assert.equal(run([e('racket',1,{legalContact:true})]).status,'review');
assert.equal(run([e('unknown')]).status,'review');
assert.equal(run([e('ground',1),e('ground',1,{t:1})]).status,'review');
console.log('26 FIP rally scenarios passed');
