'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {flightEndings,runs,wideSecondServe,twoBounces,wideTurn,wallImpact,lowNetExit}=
  require('../engine/vision/flight-endings');

const ray=(t,side,h,v,d=null,z=null)=>({t,side,h,v,d,z,ids:[String(t)]});
const play={start:3,side:1,attempts:[{}]};
const floorArc=side=>Array.from({length:31},(_,i)=>{
  const t=(i-4)*.02;
  const z=.033+(t<0?-3*t:t>.44?(t-.44)*1.5:4.905*t*(.44-t));
  return ray(6+t,side,.15+t/10,Math.atan2(z-.76,6),6,z);
});
test('two visible minima on either side need a local rise, an exit and a pause',()=>{
  for(const s of [-1,1]){
    const g=floorArc(s);
    assert.equal(twoBounces(g).winnerSide,-s);
    assert.equal(twoBounces(g.slice(0,24)),null);
    assert.equal(twoBounces(g.map(p=>({...p,v:-.1}))),null);
    assert.equal(flightEndings(g,play,7).length,0);
    const [e]=flightEndings(g,play,8);
    assert.equal(e.reason,'two_low_turns');
    assert.equal(e.confidence,'low');
    assert(e.evidence.rayIds.every(id=>g.find(p=>p.ids.includes(id))));
    const live=[...g,...g.slice(0,8).map(p=>({...p,t:p.t+1,side:-s}))];
    assert.deepEqual(flightEndings(live,play,8),[]);
  }
});
test('gaps and switches split a flight instead of bridging a missing strike',()=>{
  const g=floorArc(1);
  assert.equal(runs([...g.slice(0,10),...g.slice(18)]).length,2);
  assert.equal(runs([...g,ray(6.6,-1,.1,.2)]).length,2);
  assert.equal(runs([...g,ray(6.6,1,-1,.2)]).length,2);
});
test('lateral turn must be above the floor, followed by a continuing descent',()=>{
  const g=Array.from({length:21},(_,i)=>{
    const t=(i-10)*.02;
    return ray(6+t,1,-.82+Math.max(0,t)*1.5,-.5*t);
  });
  assert.equal(wideTurn(g).winnerSide,1);
  assert.equal(wideTurn(g.map(q=>({...q,h:.8}))),null);
  assert.equal(wideTurn(g.map(q=>({...q,v:.1}))),null);
  assert.equal(wideTurn(g.map(q=>({...q,v:q.v-.3}))),null);
});
test('a high pass or a rising exit cannot be a descending net shot',()=>{
  const g=Array.from({length:12},(_,i)=>ray(8+i*.02,-1,.42+i*.08,.22-i*.024));
  assert.equal(lowNetExit(g).winnerSide,1);
  assert.equal(lowNetExit(g.map(p=>({...p,v:p.v+.2}))),null);
  assert.equal(lowNetExit(g.map(p=>({...p,v:-p.v}))),null);
});
test('a descending wall impact can keep a monotone azimuth',()=>{
  const flight=(outgoing,sign)=>Array.from({length:19},(_,i)=>{
    const t=(i-9)/50;
    const q=-Math.expm1(-.225*t)/.225;
    const x=4.9675+(t<0?6:outgoing)*q;
    const d=4+(t<0?11:5)*q;
    const z=.9+(t<0?-4:-2.7)*q-9.81*(t-q)/.225;
    return ray(10+t,sign,Math.atan2(x*sign,d),Math.atan2(z-.76,Math.hypot(x,d)));
  });
  for(const sign of [-1,1]){
    const arc=flight(-4,sign);
    assert.ok(arc.slice(1).every((p,i)=>Math.abs(p.h)<Math.abs(arc[i].h)));
    const e=wallImpact(arc);
    assert.equal(e.winnerSide,sign);
    assert.equal(e.t,10);
    assert.deepEqual(e.evidence.vx,[6,-4]);
    assert.equal(wallImpact(flight(3,sign)),null);
    assert.equal(wallImpact(arc.slice(0,10)),null);
  }
});
test('a fence hypothesis requires a second attempt, outbound stereo and low incoming rays',()=>{
  for(const side of [-1,1]){
    const serve={side,serverX:-2,start:20,observedUntil:20.3,attempts:[{},{}]};
    const distance=t=>18*(-Math.expm1(-.225*t)/.225)-7;
    const launch=Array.from({length:14},(_,i)=>{
      const d=-distance(i*.02);
      return ray(20+i*.02,side,Math.atan2(2.5-.5*d,d),.1,d,1);
    });
    const tail=Array.from({length:10},(_,i)=>{
      const t=.52+i*.02,d=distance(t);
      return ray(20+t,-side,Math.atan2(2.5+.5*d,d),.14-i*.025);
    });
    const a=launch.concat(tail);
    assert.equal(wideSecondServe(a,serve).winnerSide,-side);
    assert.equal(wideSecondServe(a,{...serve,attempts:[{}]}),null);
    assert.equal(wideSecondServe(launch,serve),null);
    assert.equal(wideSecondServe(tail,serve),null);
    assert.equal(wideSecondServe(a.map(p=>({...p,v:.2})),serve),null);
    assert.equal(wideSecondServe(a.map(p=>({...p,h:p.d?p.h*.5:p.h})),serve),null);
    assert.deepEqual(flightEndings([...a,ray(21.3,side,.4,.12,3,1)],serve,24),[]);
  }
});
