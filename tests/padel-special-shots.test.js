'use strict';
const assert=require('node:assert/strict');
const {judgeRally}=require('../engine/rally/fip-rally');
const {judgeService}=require('../engine/rally/fip-service');
const {serviceBounce,surfaceOrder}=require('../engine/rally/contact-order');
const {createMatchEngine}=require('../engine/rally/match');
const e=(kind,side,extra={})=>({kind,side,...extra});
const rally=(seq,opts={})=>judgeRally({lastHitter:-1,ballId:'synthetic',coverageComplete:true,...opts,events:seq.map((p,i)=>({t:i+1,ballId:'synthetic',confirmed:true,...p}))});
const cases=[
 ['direct smash into opponent rear/side glass', [e('wall',1)],1,'terminal'],
 ['floor then opponent glass',[e('ground',1),e('wall',1)],null,'live'],
 ['floor then opponent fence (rulo)',[e('ground',1),e('fence',1)],null,'live'],
 ['contrapared from own glass',[e('wall',-1),e('ground',1)],null,'live'],
 ['contrapared fails to cross',[e('wall',-1),e('ground',-1)],1,'terminal'],
 ['contrapared hits own fence',[e('wall',-1),e('fence',-1)],1,'terminal'],
 ['own side and rear double wall, then valid bounce',[e('wall',-1),e('wall',-1),e('ground',1)],null,'live'],
 ['opponent floor then double wall then return',[e('ground',1),e('wall',1),e('wall',1),e('racket',1,{legalContact:true})],null,'live'],
 ['direct own mesh',[e('fence',-1)],1,'terminal'],
 ['two partners both hit',[e('racket',-1,{legalContact:true})],1,'terminal'],
 ['own partner struck by ball',[e('body_contact',-1)],1,'terminal'],
 ['por cuatro',[e('ground',1),e('exit',1,{route:'end'})],-1,'terminal'],
 ['por tres no outside play',[e('ground',1),e('exit',1,{route:'side'})],-1,'terminal',{outsideAuthorized:false}],
 ['por tres legal outside return',[e('ground',1),e('exit',1,{route:'side'}),e('racket',1,{legalContact:true}),e('ground',-1)],null,'live',{outsideAuthorized:true}],
 ['por tres outside second bounce',[e('ground',1),e('exit',1,{route:'side'}),e('ground',1)],-1,'terminal',{outsideAuthorized:true}],
 ['verified true corner',[e('corner',1)],null,'live'],
 ['verified corner then second bounce',[e('corner',1),e('ground',1)],-1,'terminal'],
 ['own corner',[e('corner',-1)],1,'terminal'],
 ['direct wall then floor still out',[e('wall',1),e('ground',1)],1,'terminal'],
 ['unknown corner cannot award',[e('corner',1,{confirmed:false})],null,'review'],
 ['ball goes back over net after valid bounce then legal return',[e('ground',1),e('cross_net',-1),e('racket',1,{legalContact:true}),e('ground',-1)],null,'live']
];
for(const [name,seq,w,s,opts] of cases){const r=rally(seq,opts);assert.equal(r.winnerSide,w,name);assert.equal(r.status,s,name);}
const box={x:[5,10],y:[10,16.975]}; // Example surveyed legal outer edges.
const line=serviceBounce({contactX:[5,5],contactY:[16.975,16.975],box});
assert.equal(line.firstBounce,'correct_box');assert.equal(line.confirmed,false);
assert.equal(serviceBounce({contactX:[4.99,5.01],contactY:[15,15],box}).status,'review');
assert.equal(serviceBounce({contactX:[4.97,4.99],contactY:[15,15],box}).firstBounce,'wrong_box');
assert.equal(serviceBounce({contactX:[6,6.01],contactY:[16.96,16.99],box}).status,'review');
assert.equal(serviceBounce({contactX:[6,6.01],contactY:[16.90,16.91],box}).firstBounce,'correct_box');
assert.equal(surfaceOrder({floorInterval:[1,1.01],wallInterval:[1.02,1.03]}).orders[0],'floor_first');
assert.equal(surfaceOrder({floorInterval:[1.02,1.03],wallInterval:[1,1.01]}).orders[0],'wall_first');
assert.equal(surfaceOrder({floorInterval:[1,1.03],wallInterval:[1.02,1.04]}).status,'unresolved_order');
assert.equal(surfaceOrder({floorInterval:[1,1.03],wallInterval:[1.02,1.04],cornerWitness:true}).orders.length,3);
const base={confirmed:true,coverageComplete:true,receiverReady:true,receiverAttemptedReturn:true,feetLegal:true,preHitBounceLegal:true,preHitBallInBox:true,heightLegal:true,footGrounded:true,missedIntentionalSwing:false,netTouched:false,playerHitAfterNet:false,serverTeamBodyHit:false,receiverHitBeforeBounce:false,firstBounce:line.firstBounce,fenceBeforeSecondBounce:false,directDoorExit:false};
assert.equal(judgeService(base).status,'legal');
assert.equal(judgeService({...base,netTouched:true,firstBounce:'own'}).status,'fault');
assert.equal(judgeService({...base,netTouched:true}).status,'let');
assert.equal(judgeService({...base,fenceBeforeSecondBounce:true}).status,'fault');
assert.equal(judgeService({...base,firstBounce:null}).status,'review');
// First serve net fault consumes attempt, not point. A second-serve let
// preserves attempt 2. A second fault loses one point, not two.
const m=createMatchEngine({players:[{id:'a',team:0},{id:'b',team:1},{id:'c',team:0},{id:'d',team:1}]});
let t=0;const ev=(kind,extra)=>m.consume({id:String(++t),t,kind,confirmed:true,...extra});
const serve=()=>ev('serve',{playerId:'a',court:'right',ballId:'b'});
serve();assert.equal(ev('serve_fault',{ballId:'b'}).attempt,2);assert.equal(m.snapshot().points[1],0);
serve();assert.equal(ev('serve_let',{ballId:'b'}).attempt,2);
serve();assert.equal(ev('serve_fault',{ballId:'b'}).points[1],1);
console.log('Padel special shots: 21 rally scenarios, 9 boundary checks, 5 service cases and attempt transitions passed');
