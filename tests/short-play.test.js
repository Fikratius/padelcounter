'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {shortPlayEndings}=require('../engine/vision/short-play');

function observation(t,side,x,d,z,paired=true) {
  return {t,side,h:Math.atan2(x,d),v:Math.atan2(z-.76,Math.hypot(x,d)),
    d:paired?d:null,z:paired?z:null,ids:paired?[t+'/a',t+'/b']:[t+'/a']};
}

function chase(side,flank,start) {
  const t=start+4,x=flank*3.4;
  const play=[observation(t-.32,-side,x,1.9,1.4,false)];
  for(let i=-1;i<=5;i++){
    const u=i*.02;
    play.push(observation(t+u,side,x,6+15*u,.033+(u<0?-5:4)*u-4.9*u*u,i>0));
  }
  const poses=Array.from({length:15},(_,i)=>{
    const u=(i-1)*.2;
    const d=Math.min(8,3+Math.max(0,u)*2.8);
    return {t:t+u,feet:[{x,d,side},{x:-2*flank,d:4.7,side}]};
  });
  return {play,poses,serve:{start,side},limit:t+3.5,t};
}

function sweep(side,flank,start) {
  const play=[],poses=[],t=start+2,pass=t+2.4;
  for(let i=0;i<=36;i++){
    const u=i*.02,x=flank*(6*u-2.1);
    play.push(observation(t+u,side,x,3+.2*u,1+4.9*u*(.72-u),Math.abs(x)<1.4));
  }
  for(let i=0;i<=40;i++){
    const u=i*.02;
    play.push(observation(pass+u,side,flank*(1.55-2*u),2.8+2.3*u,.05+4.9*u*(.8-u)));
  }
  for(let i=0;i<26;i++){
    const u=i*.2;
    const receiver={side,x:-flank*Math.max(.2,2-1.6*Math.max(0,u-2)),d:3+1.6*Math.max(0,u-2.2)};
    const sender={side,x:2*flank,d:3};
    poses.push({t:t+u,feet:i%2?[receiver,sender]:[sender,receiver]});
  }
  return {play,poses,serve:{start,side},limit:pass+3,t:t+.72,pass};
}

const decide=({play,serve,limit,poses})=>shortPlayEndings(play,serve,limit,poses);

for(const [scene,reason] of [[chase,'wide_bounce_then_chase'],[sweep,'lateral_flight_then_retrieval']]){
  test(reason+' follows the observed half, is time invariant and cites only measured rays',()=>{
    for(const side of [-1,1])for(const flank of [-1,1]){
      const input=scene(side,flank,side<0?120:2);
      const results=decide(input);
      assert.equal(results.length,1);
      const [e]=results;
      assert.equal(e.reason,reason);
      assert.equal(e.winnerSide,-side);
      assert.equal(e.confidence,'low');
      assert.ok(e.alternative);
      assert.ok(Math.abs(e.t-input.t)<1e-6);
      const ids=new Set(input.play.flatMap(q=>q.ids));
      assert.ok(e.evidence.rayIds.length>0&&e.evidence.rayIds.every(id=>ids.has(id)));
      assert.ok(e.evidence.poseTimes.length>0&&
        e.evidence.poseTimes.every(t=>input.poses.some(q=>q.t===t)));
    }
  });
  test(reason+' abstains without position support, stereo, time to reset or with a live return',()=>{
    const input=scene(1,1,2);
    assert.deepEqual(decide({...input,poses:[]}),[]);
    assert.deepEqual(decide({...input,play:input.play.map(q=>({...q,d:null,z:null}))}),[]);
    assert.deepEqual(decide({...input,limit:input.limit-1.2}),[]);
    const returned=[0,.03,.06].map(u=>observation(input.limit-1.7+u,-1,.3,2+14*u,1.6));
    assert.deepEqual(decide({...input,play:input.play.concat(returned)}),[]);
  });
}

test('a defender already at the bounce or staying put cannot be a late chase',()=>{
  const input=chase(1,1,4);
  for(const d of [6,3]){
    const poses=input.poses.map(p=>({...p,feet:p.feet.map(f=>({...f,d}))}));
    assert.deepEqual(decide({...input,poses}),[]);
  }
  assert.deepEqual(decide({...input,play:input.play.slice(1)}),[]);
  const late=observation(input.t+1.5,-1,1,2,1.3);
  assert.deepEqual(decide({...input,play:input.play.concat(late)}),[]);
});

test('a lateral flight and a slow pass are individually ambiguous',()=>{
  const input=sweep(1,-1,3);
  assert.deepEqual(decide({...input,play:input.play.filter(q=>q.t>=input.pass)}),[]);
  assert.deepEqual(decide({...input,play:input.play.filter(q=>q.t<input.pass)}),[]);
  const deep=input.play.map(q=>q.t>=input.pass?q:{...q,d:q.d&&q.d+5});
  assert.deepEqual(decide({...input,play:deep}),[]);
});

test('a rounded elevation minimum needs a calibrated mono tie and a stereo rise',()=>{
  const input=chase(-1,1,7);
  const play=input.play.filter(q=>q.t<=input.t||q.t>input.t+.03);
  const [,before,bounce]=play;
  const ray={camera:'a',angularSigma:.0015};
  before.rayEvidence=[ray];
  bounce.rayEvidence=[ray];
  before.v=bounce.v-.0016;
  assert.equal(decide({...input,play})[0]?.t,input.t);
  for(const change of [{v:bounce.v-.004},{rayEvidence:[]},
    {rayEvidence:[{...ray,camera:'b'}]},{rayEvidence:[{...ray,angularSigma:.0001}]}]){
    const changed=play.map(q=>q===before?{...q,...change}:q);
    assert.deepEqual(decide({...input,play:changed}),[]);
  }
  assert.deepEqual(decide({...input,play:play.slice(2)}),[]);
});

test('range noise at the end of a pass does not tilt the whole trajectory',()=>{
  const input=sweep(1,-1,3);
  const play=input.play.map(q=>{
    const u=q.t-input.pass;
    if(Math.abs(u-.6)<.001)return {...q,d:q.d+.35};
    if(Math.abs(u-.74)<.001)return {...q,d:q.d-.35};
    return q;
  });
  assert.equal(decide({...input,play})[0]?.reason,'lateral_flight_then_retrieval');
  for(const change of [{d:5.5},{z:.4}]){
    const broken=play.map(q=>Math.abs(q.t-input.pass-.4)<.001?{...q,...change}:q);
    assert.deepEqual(decide({...input,play:broken}),[]);
  }
});
