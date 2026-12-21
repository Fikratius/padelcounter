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

function centreScene(start,side,flank,serverX) {
  const {ball,poses}=scene(start,side,flank);
  for (const q of ball) q.h=Math.atan2(flank*(.85-.24*(8-q.d)),q.d);
  for (const p of poses) for (const f of p.feet) {
    if (f.side===side && f.d>6) f.x=serverX;
  }
  return {ball,poses};
}

for (const side of [-1,1]) for (const flank of [-1,1]) {
  test('a stable near-centre server needs a clear diagonal, side '+side+', flank '+flank,()=>{
    const {ball,poses}=centreScene(5,side,flank,.06*flank);
    const [serve]=serveWindows(ball,poses);
    assert.equal(serve.serverX,.06*flank);
    assert.equal(serve.projectedX,.85*flank);
    const shallow=ball.map(q=>({...q,h:Math.atan2(flank*(.85-.06*(8-q.d)),q.d)}));
    assert.deepEqual(serveWindows(shallow,poses),[]);
    const moving=poses.map((q,i)=>({...q,feet:q.feet.map(f=>
      f.side===side && f.d>6?{...f,x:[-.8,.03,.8][i%3]}:f)}));
    assert.deepEqual(serveWindows(ball,moving),[]);
    assert.deepEqual(serveWindows(ball,poses.map(q=>({...q,feet:q.feet.filter(f=>f.x!==2)}))),[]);
  });
}

test('one clipped receiver requires an earlier full setup and the other receiver holding position',()=>{
  const {ball,poses}=centreScene(5,-1,1,.08);
  const full=poses.find(q=>q.feet.length===4);
  const earlier=[2.9,3.1].map(t=>({...full,t}));
  const clipped=poses.map(p=>({...p,feet:p.feet.filter(f=>f.side<0 || f.x<0)}));
  assert.deepEqual(serveWindows(ball,clipped),[]);
  const [serve]=serveWindows(ball,[...earlier,...clipped]);
  assert.equal(serve.partialFormation,true);
  const shifted=clipped.map(p=>({...p,feet:p.feet.map(f=>f.side>0?{...f,x:f.x+2}:f)}));
  assert.deepEqual(serveWindows(ball,[...earlier,...shifted]),[]);
});

test('stationary mono flash during reset is distinct from a moving or stereo return',()=>{
  const a=centreScene(5,1,-1,0), b=centreScene(11,1,-1,0), c=centreScene(17,1,1,0);
  const flash=Array.from({length:4},(_,i)=>({t:8+i*.02,side:-1,d:null,z:null,
    h:.3-.003*i,v:-.06-.001*i,ids:['reflection/'+i]}));
  const count=between=>serveWindows([...a.ball,...between,...b.ball,...c.ball],
    [...a.poses,...b.poses,...c.poses]).map(r=>r.attempts.length);
  assert.deepEqual(count(flash),[2,1]);
  assert.deepEqual(count(flash.map((q,i)=>({...q,h:q.h+i*.03}))),[1,1,1]);
  assert.deepEqual(count(flash.slice(0,3).map((q,i)=>({...q,v:q.v+i*.03}))),[1,1,1]);
  assert.deepEqual(count(flash.map((q,i)=>({...q,d:5+i*.25,ids:[...q.ids,'pair/'+i]}))),[1,1,1]);
  assert.deepEqual(count([{...flash[0],side:1,d:2}]),[1,1,1]);
});

function measured(t,side,d,x,z) {
  return {t,side,d,z,h:Math.atan2(x,d),v:Math.atan2(z-.76,Math.hypot(d,x)),
    ids:[t+'/left',t+'/right']};
}

test('a rising partial track is only a same-flank retry after a measured low preparation',()=>{
  const first=centreScene(5,-1,1,.05);
  const second=centreScene(11,-1,1,.05);
  const prep=[10.96,11,11.04].map(t=>measured(t,-1,7.5,.9,.09));
  const lift=Array.from({length:17},(_,i)=>{
    const dt=i/50;
    return measured(11.16+dt,-1,6.5-3.5*dt,.38-4.1*dt,.8+5*dt);
  });
  const poses=[...first.poses,...second.poses];
  const ball=[...first.ball,...prep,...lift];
  const [serve]=serveWindows(ball,poses);
  assert.equal(serve.method,'partial_retry');
  assert.deepEqual(serve.attempts.map(q=>q.start),[first.ball[0].t,lift[0].t]);
  assert.deepEqual(serve.preparationRayIds,prep.flatMap(q=>q.ids));
  assert.deepEqual(serve.rayIds,lift.filter(q=>q.t<=serve.observedUntil).flatMap(q=>q.ids));
  assert.deepEqual(serveWindows(ball.filter(q=>q.t<=serve.observedUntil),
    poses.filter(q=>q.t<=serve.observedUntil)),[serve]);
  assert.deepEqual(serveWindows([...prep,...lift],poses),[]);
  const original=serveWindows(first.ball,poses);
  assert.deepEqual(serveWindows([...first.ball,...lift],poses),original);

  // A noisy initial range shortens the endpoint chord. The service-line
  // fit needs both the low preparation and a continuous rising bearing.
  const noisy=lift.map((q,i)=>i===0?{...q,d:q.d-.4}:q);
  const retry=arc=>serveWindows([...first.ball,...prep,...arc],poses);
  const [recovered]=retry(noisy);
  assert.equal(recovered.method,'partial_retry');
  assert.equal(recovered.attempts.length,2);
  assert.deepEqual(recovered.preparationRayIds,prep.flatMap(q=>q.ids));
  assert.deepEqual(retry(noisy.map(q=>({...q,v:.1}))),original);
  assert.deepEqual(retry(noisy.map(q=>({...q,d:6}))),original);
  assert.deepEqual(serveWindows([...prep,...noisy],poses),[]);
  assert.deepEqual(serveWindows([...first.ball,measured(8,-1,2,-1,1),...prep,...lift],poses),original);
});

test('a short gap needs a closing stereo fragment, continued bearings and server advance',()=>{
  const {poses}=scene(5,-1,-1);
  for (const pose of poses) {
    const server=pose.feet.find(f=>f.side===-1 && f.d>6);
    if (server) server.d=8-1.6*(pose.t-4.8);
  }
  const distant=measured(5.02,-1,9,.1,3.2);
  const path=Array.from({length:4},(_,i)=>{
    const p=measured(5.24+i*.02,-1,2.8-.35*i,1+.06*i,1.3);
    return i<2?p:{...p,d:null,z:null,ids:p.ids.slice(1)};
  });
  const ball=[distant,...path];
  const [serve]=serveWindows(ball,poses);
  assert.equal(serve.method,'short_stereo_departure');
  assert.equal(serve.gapSeconds,.22);
  assert.equal(serve.projectedX,null);
  assert.equal(serve.start,path[0].t);
  assert.equal(serve.observedUntil,path.at(-1).t);
  assert.deepEqual(serve.rayIds,path.flatMap(p=>p.ids));
  assert.deepEqual(serveWindows(ball.slice(0,-1),poses),[]);
  assert.deepEqual(serveWindows(ball,poses.filter(p=>p.t<=serve.observedUntil)),[serve]);
  assert.deepEqual(serveWindows(ball,scene(5,-1,-1).poses),[]);
  assert.deepEqual(serveWindows([{...distant,t:4.7},...path],poses),[]);
  const mono={...distant,t:5.04,d:null,z:null,ids:['tail']};
  const afterTail=tail=>serveWindows([distant,tail,...path],poses);
  assert.deepEqual(afterTail(mono),[serve]);
  assert.deepEqual(afterTail({...mono,h:mono.h+.1}),[]);
  assert.deepEqual(afterTail({...mono,side:1}),[]);
  assert.deepEqual(afterTail({...mono,t:5.16}),[]);
  assert.deepEqual(serveWindows([distant,...path.map(p=>({...p,h:-p.h}))],poses),[]);
  assert.deepEqual(serveWindows([distant,...path.map(p=>({...p,h:.35}))],poses),[]);
  assert.deepEqual(serveWindows([distant,{...path[0],d:2},...path.slice(1)],poses),[]);
});
