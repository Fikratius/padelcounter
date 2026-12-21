'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {flightEndings,deepFloor,incomingWall,backGlass}=require('../engine/vision/flight-endings');

const ray=(t,side,d,z,x=.7)=>({t:t+5,side,d,z,ids:[String(t)],
  v:Math.atan2(z-.76,Math.hypot(d,x)),h:Math.atan2(x,d)});
const serve={side:1,start:1,attempts:[{}]};
function arrival(side,height=.64) {
  return Array.from({length:16},(_,i)=>{
    const t=(i-20)*.02,q=-Math.expm1(-.225*t)/.225;
    return ray(t,side,9.9675+12*q,height-5*q-9.81*(t-q)/.225);
  });
}
function departing(side) {
  return Array.from({length:14},(_,i)=>ray(.12+i*.02,side,9-i*.13,.09+i*.035));
}

test('back wall requires a fitted aerial arrival, gap and measured reversal on either end',()=>{
  for(const s of [-1,1]){
    const a=arrival(s),b=departing(s),play=[...a,...b];
    const model=incomingWall(a);
    assert(Math.abs(model.height-.64)<.001);
    assert(Math.abs(model.eta-.10)<.001);
    assert.equal(backGlass(a,a),null);
    const e=backGlass(a,play);
    assert.equal(e.winnerSide,s);
    assert.equal(e.confidence,'low');
    assert(e.evidence.rayIds.every(id=>play.some(p=>p.ids.includes(id))));
    assert.deepEqual(flightEndings(play,serve,6),[]);
    assert.equal(flightEndings(play,serve,8)[0].reason,'back_glass_before_floor');
    assert.equal(incomingWall(arrival(s,.04)),null);
    assert.equal(incomingWall(a.map(p=>({...p,d:null}))),null);
    assert.equal(backGlass(a,[...a,...b.map(p=>({...p,side:-s}))]),null);
    assert.equal(backGlass(a,[...a,...b.map(p=>({...p,d:8}))]),null);
    assert.equal(backGlass(a,[...play,ray(.8,s,2,1.3)]),null);
    assert.equal(backGlass(a,[...play,ray(1,-s,3,1.2)]),null);
  }
});

test('deep bounce must still travel towards the back and cannot score during a return',()=>{
  for(const s of [-1,1]){
    const g=Array.from({length:27},(_,i)=>{
      const t=(i-13)*.02;
      return ray(t,s,8+4*t,.04+(t<0?-9:6)*t-4.9*t*t);
    });
    const h=deepFloor(g);
    assert.equal(h.winnerSide,-s);
    assert.equal(h.confidence,'low');
    assert.equal(deepFloor(g.map(p=>({...p,d:8}))),null);
    assert.equal(deepFloor(g.map(p=>({...p,v:p.v+.1}))),null);
    assert.equal(deepFloor(g.slice(0,16)),null);
    assert.deepEqual(flightEndings(g,serve,7),[]);
    assert.deepEqual(flightEndings(g,serve,9),[]);
    assert.equal(flightEndings(g,serve,10)[0].winnerSide,-s);
    const late=[...g,...g.slice(0,4).map(q=>({...q,t:q.t+4.8,side:-s}))];
    assert.deepEqual(flightEndings(late,serve,11),[]);
    const live=[...g,...g.slice(0,4).map(q=>({...q,t:q.t+3.4,side:-s}))];
    assert.deepEqual(flightEndings(live,serve,10),[]);
  }
});
