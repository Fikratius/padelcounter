'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const {camerasForMount} = require('../engine/vision/observability');
const {observe} = require('../engine/vision/rig-game');
const {serveWindows} = require('../engine/vision/serve-windows');

// Generate independent measured rays from both sides of the net. The server
// is out of frame until 200 ms before the stroke. The first 240 ms of the
// ball flight are hidden, and the receiving pair never sees the ball.
function scene(start=5, side=-1, flank=1, mountSide=1) {
  const cameras = camerasForMount(mountSide);
  const frames = [];
  for (let i=-90; i<=23; i++) {
    const dt=i/50, t=start+dt, readyAt=t+.06;
    const frame={t,readyAt,candidates:[]};
    if (i%10===0) {
      const positions=[[-2,3,side],[2,8,-side],[-2,7,-side]];
      if (i>=-10) positions.push([flank*2.7,8,side]);
      frame.players={t,readyAt,players:positions.map(([x,d,s])=>({
        xy:[5+x,10+d*s],side:s,observed:true
      }))};
    }
    if (i>=12) {
      const xyz=[side*(8-16*dt),flank*(2.25-5*dt),.9+2*dt-4.905*dt*dt];
      for (const c of cameras.filter(c=>c.side===side)) {
        const ray=xyz.map((v,k)=>v-c.o[k]);
        frame.candidates.push({side,camera:c.id,origin:c.o,direction:ray.map(v=>v/Math.hypot(...ray)),
          observationId:t+'/'+c.id,provenance:'input_ray',angularSigma:.0006,readyAt});
      }
    }
    frames.push(frame);
  }
  return observe({start:start-2,end:start+1,mountSide,frames});
}

for (const mount of [-1,1]) for (const side of [-1,1]) {
  test('stereo departure under occlusion, mount '+mount+', serving side '+side,()=>{
    const {ball,poses}=scene(317,side,-1,mount);
    const trace=[];
    const rallies=serveWindows(ball,poses,trace);
    assert.equal(rallies.length,1);
    const [q]=rallies;
    assert.equal(q.start,ball[0].t);
    assert.equal(q.side,side);
    assert.equal(q.serverX,-2.7);
    assert.equal(q.closingSpeed,16);
    assert.equal(q.attempts.length,1);
    assert.deepEqual(q.rayIds,ball.filter(b=>b.t<=q.observedUntil).flatMap(b=>b.ids));
    assert.equal(trace.at(-1).stage,'accepted');
    const prefix=t=>serveWindows(ball.filter(b=>b.t<=t),poses.filter(p=>p.t<=t));
    assert.deepEqual(prefix(q.observedUntil-.01),[]);
    assert.deepEqual(prefix(q.observedUntil),rallies);
  });
}

test('preparation, a retreating ball and unsupported formation never suffice',()=>{
  const {ball,poses}=scene();
  const reject=(b,p=poses)=>assert.deepEqual(serveWindows(b,p),[]);
  reject(ball.map(q=>({...q,d:8})));
  reject(ball.map(q=>({...q,d:8-q.d})));
  reject(ball.map(q=>({...q,h:Math.atan2(2.5,q.d)})));
  reject(ball.map(q=>({...q,h:-q.h})));
  reject(ball.map(q=>({...q,d:null})));
  reject(ball.slice(0,4));
  reject(ball,[]);
  reject(ball,poses.map(p=>({...p,feet:p.feet.slice(0,3)})));
  reject(ball,poses.map(p=>({...p,feet:p.feet.map(f=>f.side===1?{...f,d:2}:f)})));
});

test('a same-box retry replaces the attempt but retains its independent rays',()=>{
  const first=scene(), second=scene(11), next=scene(17,-1,-1);
  const [a,b]=serveWindows([...first.ball,...second.ball,...next.ball],
    [...first.poses,...second.poses,...next.poses]);
  assert.equal(a.start,second.ball[0].t);
  assert.deepEqual(a.attempts.map(q=>q.start),[first.ball[0].t,second.ball[0].t]);
  assert.ok(a.attempts[0].rayIds.every(id=>!a.rayIds.includes(id)));
  assert.equal(b.start,next.ball[0].t);
  assert.equal(b.attempts.length,1);
});

test('an intervening exchange blocks grouping across missing points',()=>{
  const first=scene(), second=scene(11);
  const returned=first.ball.map(q=>({...q,t:q.t+2,side:1,ids:q.ids.map(id=>'other/'+id)}));
  const starts=serveWindows([...first.ball,...returned,...second.ball],[...first.poses,...second.poses]);
  assert.deepEqual(starts.map(q=>q.attempts.length),[1,1]);
});
