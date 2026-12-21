'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {returnEndings}=require('../engine/vision/return-endings');

const serve={start:1};
const scale=t=>-Math.expm1(-.225*t)/.225;
const fall=t=>9.81*(t-scale(t))/.225;
function ray(t,side,d,x,z,mono=false){
  return {t,side,h:Math.atan2(x,d),v:Math.atan2(z-.76,Math.hypot(x,d)),
    d:mono?null:d,z:mono?null:z,ids:mono?[String(t)]:[t+'/L',t+'/R']};
}

test('only an unreachable singleton may be discarded after a glass rebound',()=>{
  for(const s of [-1,1]){
    const approach=Array.from({length:18},(_,i)=>{
      const t=(i-22)/50;
      return ray(5+t,s,9.9675+10*scale(t),.4,.85-4*scale(t)-fall(t));
    });
    const exit=Array.from({length:14},(_,i)=>{
      const t=(i+4)/50;
      return ray(5+t,s,9.9675-6*scale(t),.4,.05+Math.abs(t-.17)*3);
    });
    const gap=ray(5.19,-s,3,1,1,true);
    const play=(...extra)=>[...approach,...exit,...extra].sort((a,b)=>a.t-b.t);
    const [e]=returnEndings(play(gap),serve,9);
    assert.equal(e.reason,'back_glass_before_floor');
    assert.equal(e.winnerSide,s);
    assert.deepEqual(e.evidence.ignoredRayIds,gap.ids);
    assert.deepEqual(returnEndings(play(),serve,9),[]); // Already covered by flightEndings.
    assert.deepEqual(returnEndings(play(gap),serve,6),[]);
    assert.deepEqual(returnEndings(play(gap,ray(5.195,-s,3,1,1,true)),serve,9),[]);
    assert.deepEqual(returnEndings(play(ray(5.19,-s,3,1,1)),serve,9),[]);
    assert.deepEqual(returnEndings(play(gap,ray(5.62,s,2,.3,1)),serve,9),[]);
    const bracket=play(gap),i=bracket.indexOf(gap);
    const mono=bracket.map((p,j)=>j===i-1?asMono(p):p);
    const [recovered]=returnEndings(mono,serve,9);
    assert.deepEqual(recovered.evidence.bracketRayIds,
      [[...mono[i-1].ids,...mono[i-2].ids,...mono[i+1].ids]]);
    assert.deepEqual(returnEndings(mono.map((p,j)=>j===i-2?asMono(p):p),serve,9),[]);
    assert.deepEqual(returnEndings(mono.map((p,j)=>j===i-1?{...p,h:p.h+.15}:p),serve,9),[]);

    // Alternate range bias without moving the measured bearing. Require
    // agreement when withholding each endpoint, including the last pair.
    const noisy=bracket.map((p,j)=>j<approach.length?{...p,d:p.d+(j%2?.41:-.41)}:p);
    const [checked]=returnEndings(noisy,serve,9);
    assert.ok(Math.abs(checked.evidence.crossCheckHeight-checked.evidence.projectedHeight)<.1);
    assert.deepEqual(checked.evidence.rayIds,e.evidence.rayIds);
    const inconsistent=noisy.map((p,j)=>j===0?{...p,d:p.d-1}:p);
    assert.deepEqual(returnEndings(inconsistent,serve,9),[]);
  }
});

function asMono(p){return {...p,d:null,z:null,ids:p.ids.slice(0,1)};}

test('a split stereo fit requires opposite range support and a sustained sweep',()=>{
  for(const s of [-1,1])for(const w of [-1,1]){
    const poses=formation(s,w,true);
    const play=drive(s,w,true).map((p,i)=>i>=3&&i<12?asMono(p):p);
    const [e]=returnEndings(play,serve,10,poses);
    assert.equal(e.winnerSide,-s);
    assert.deepEqual(e.evidence.rayIds,play.flatMap(p=>p.ids));
    assert.deepEqual(returnEndings([...play.slice(0,-1),asMono(play.at(-1))],serve,10,poses),[]);
    assert.deepEqual(returnEndings(play.map((p,i)=>i===1?asMono(p):p),serve,10,poses),[]);
    assert.deepEqual(returnEndings(play.map((p,i)=>i===7?{...p,h:-p.h}:p),serve,10,poses),[]);
  }
});

test('two low bearings require a rising ball and a continuous defender retreat',()=>{
  for(const s of [-1,1])for(const w of [-1,1]){
    const play=[...drive(s,w,false).slice(0,-2),ray(5.92,-s,3.5,2*w,.09,true)];
    const poses=formation(s,w,false).map(({t,feet})=>({t,feet:feet.map((f,i)=>
      i===2?{...f,d:Math.min(7,3.5+(t-5.9)*3)}:f)}));
    const [e]=returnEndings(play,serve,10,poses);
    assert.equal(e.winnerSide,s);
    assert.deepEqual(returnEndings(play,serve,10,formation(s,w,false)),[]);
    assert.deepEqual(returnEndings(play,serve,10,poses.filter(p=>p.t!==6.2)),[]);
    assert.deepEqual(returnEndings(drive(s,w,false).slice(0,-1),serve,10,poses),[]);
  }
});

function drive(s,wing,volley,height=1.4){
  const flight=(t,mono)=>ray(5+t,t<0?s:-s,Math.abs(13*scale(t)),
    wing*(1+2*scale(t)),height-fall(t),mono);
  const a=Array.from({length:12},(_,i)=>flight((i-14)/50,false));
  if(volley)return [...a,flight(.08,true),flight(.24,false)];
  const low=[0,.02,.04].map(dt=>ray(5.9+dt,-s,3.5,2*wing,.0325+dt,true));
  return [...a,flight(.06,true),flight(.08,true),flight(.1,true),...low];
}
function formation(s,wing,volley){
  return Array.from({length:25},(_,i)=>{
    const t=i*.2;
    const back=volley&&t>1?4.5:2.5;
    const d=volley?(t>3?1.4:3.7):(t>1.5?6.5:3.5);
    return {t:5+t,feet:[{side:s,x:back*wing,d:7},{side:s,x:-wing,d:6},
      {side:-s,x:wing*2,d},{side:-s,x:-2*wing,d:volley?d:3.5}]};
  });
}

test('a dropout by itself is insufficient to identify a passing return',()=>{
  for(const s of [-1,1])for(const w of [-1,1]){
    const play=drive(s,w,true),poses=formation(s,w,true);
    const [e]=returnEndings(play,serve,10,poses);
    assert.equal(e.winnerSide,-s);
    assert.equal(e.reason,'interception_then_wide_chase');
    assert.equal(e.confidence,'low');
    assert.equal(e.evidence.lastRay,play.at(-1).t);
    assert.deepEqual(returnEndings(play,serve,10),[]);
    assert.deepEqual(returnEndings(play,serve,8,poses),[]);
    assert.deepEqual(returnEndings(play,serve,10,poses.filter(p=>p.t<6||p.t>7.5)),[]);
    assert.deepEqual(returnEndings(drive(s,w,true,.85),serve,10,poses),[]);
    assert.deepEqual(returnEndings([...play,ray(6,s,4,0,2)],serve,10,poses),[]);
    const resumed=[...play,ray(9,-s,1.7,0,1.4),ray(9.1,-s,.4,1,1.3)];
    assert.deepEqual(returnEndings(resumed,serve,10,poses),[]);
  }
});

test('projected low ray requires both the crossing and a deep chase',()=>{
  for(const s of [-1,1])for(const w of [-1,1]){
    const play=drive(s,w,false),poses=formation(s,w,false);
    const [e]=returnEndings(play,serve,10,poses);
    assert.equal(e.winnerSide,s);
    assert.equal(e.reason,'crossing_then_low_chase');
    assert.equal(e.evidence.netHeight,1.4);
    assert.equal(e.evidence.floorDepthBound,3.5);
    assert.deepEqual(e.evidence.rayIds,play.flatMap(p=>p.ids));
    assert.deepEqual(returnEndings(play.slice(-3),serve,10,poses),[]);
    assert.deepEqual(returnEndings(play,serve,10,poses.filter(p=>p.t<6.5)),[]);
    assert.deepEqual(returnEndings(play,serve,8,poses),[]);
    assert.deepEqual(returnEndings(play.map(p=>p.t>5?{...p,h:-p.h}:p),serve,10,poses),[]);
    assert.deepEqual(returnEndings([...play,ray(7,s,2,1,1)],serve,10,poses),[]);
    const crowded=poses.map(p=>({...p,feet:[...p.feet.slice(0,3),{side:-s,x:3*w,d:7}]}));
    assert.deepEqual(returnEndings(play,serve,10,crowded),[]);
  }
});
