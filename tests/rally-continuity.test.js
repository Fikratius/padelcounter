'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {receiverChase,restartedExchange,stalledAt}=require('../engine/vision/rally-continuity');

const series=(t,side,n=9)=>Array.from({length:n},(_,i)=>({
  side,t:t+i/50,h:.75-i*.02,v:.12-.028*i,d:null,ids:[String(t)+'/'+i]}));

test('deep chase needs a diagonal, a corner retreat and an advancing team on either end',()=>{
  for(const s of [-1,1]){
    const serve={start:1,side:s,projectedX:-1};
    const ball=series(1.6,-s);
    const players=Array.from({length:26},(_,j)=>{
      const t=.4+j*.2,wide=t>1.8&&t<3.2;
      return {t,feet:[{side:s,x:1,d:t<2?7.1:3.5},{side:s,x:-2,d:3},
        {side:-s,x:wide?4.1:3,d:wide?8.6:7.8},{side:-s,x:-2.2,d:7}]};
    });
    const check=(g,ps=players,end=7)=>receiverChase(g,serve,end,ps);
    assert.equal(check(ball).winnerSide,s);
    assert.equal(check(ball).confidence,'low');
    assert.equal(check(ball,players,5),undefined);
    assert.equal(check([...ball,...series(4.4,s)]),undefined);
    assert.equal(check(ball.map(p=>({...p,h:-p.h}))),undefined);
    assert.equal(check(ball,players.slice(0,14)),undefined);
    assert.equal(check([],players),undefined);
    assert.equal(check(ball,[]),undefined);
  }
});

test('same box restart requires a real interruption and regrouping, never cancels a point',()=>{
  const prior={serve:{side:1,start:1,serverX:1},reason:'unknown_ending'};
  const next={side:1,start:33,attempts:[{start:33}],serverX:1.5};
  const rays=[...series(4,1),...series(6,-1),...series(14,-1)];
  const poses=[10,10.2,10.4].map(t=>({t,feet:[{side:1,d:1.8},{side:-1,d:3.2}]}));
  const result=restartedExchange(prior,next,rays,poses);
  assert.equal(result.previous,prior.serve);
  assert.deepEqual(result.quiet,[6.16,14]);
  assert.equal(restartedExchange(prior,next,rays,[]),undefined);
  assert.equal(restartedExchange(prior,{...next,serverX:-1},rays,poses),undefined);
  assert.equal(restartedExchange(prior,{...next,side:-1},rays,poses),undefined);
  for(const reason of ['two_low_turns','competing_outcomes']){
    assert.equal(restartedExchange({...prior,reason},next,rays,poses),undefined);
  }
  assert.equal(restartedExchange(prior,next,[...rays,...series(10,1)].sort((a,b)=>a.t-b.t),poses),undefined);
});

test('a lone glint cannot extend a flight or resolve a coverage gap',()=>{
  const rays=[...series(1,1),...series(4,-1,1)];
  assert.equal(stalledAt(rays,6),undefined);
  assert.equal(stalledAt(rays,6.5),1.16);
  assert.equal(stalledAt([...rays,...series(6,1)],6.5),undefined);
});
