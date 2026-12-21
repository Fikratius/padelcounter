'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {camerasForMount}=require('../engine/vision/observability');
const {observe,analyzeRigGame}=require('../engine/vision/rig-game');
const {netApproach,shortStereoNet}=require('../engine/vision/net-approach');

// 50 Hz. A low approach at 12.5 m/s loses stereo 2 m before the plane.
// The ball drops out near the tape, then reappears below the same camera.
function scene(mountSide,side) {
  const cams=camerasForMount(mountSide).filter(c=>c.side===side);
  const frames=Array.from({length:400},(_,tick)=>{
    const t=tick/50, readyAt=t+.06;
    const frame={t,readyAt,candidates:[]};
    function add(cam,ray) {
      const length=Math.hypot(...ray);
      frame.candidates.push({side,camera:cam.id,origin:cam.o,direction:ray.map(x=>x/length),
        provenance:'input_ray',observationId:tick+'/'+cam.id,readyAt,angularSigma:.0006});
    }
    function mono(h,v) {
      add(cams[side===1?1:0],[side*Math.cos(h)*Math.cos(v),side*Math.sin(h)*Math.cos(v),Math.sin(v)]);
    }
    if (tick>=15&&tick<95&&tick%10===0) {
      frame.players={t,readyAt,players:[[3,2],[7,6],[3,18],[7,17]].map(([x,y])=>({
        xy:[5+(x-5)*side,10+(y-10)*side],side:Math.sign(y-10)*side,observed:true
      }))};
    }
    if (tick>=110&&tick<=120) mono(.26,.17-.02*(tick-110)); // diagonal serve
    if (tick>=194&&tick<=206) {
      const dt=t-4, xyz=[side*(2-12.5*dt),side*.36,.9-dt-4.905*dt*dt];
      for(const cam of cams) {
        if(tick>200&&Math.sign(cam.o[1])!==side) continue;
        add(cam,xyz.map((x,j)=>x-cam.o[j]));
      }
    }
    if (tick===215||tick===216) mono(1.15,tick===215?-.45:-.58);
    return frame;
  });
  return {start:0,end:8,mountSide,frames};
}

function ending(device,enabled=true) {
  const {rallies}=analyzeRigGame(device,{allowMonoNet:enabled});
  assert.equal(rallies.length,1,'expected exactly one serve');
  return rallies[0];
}

for (const mount of [-1,1]) for (const side of [-1,1]) {
  const label='mount '+mount+', incoming side '+side;

  test('low net return needs measured stereo and mono evidence, '+label,()=>{
    const device=scene(mount,side);
    const {ball}=observe(device);
    const i=ball.findIndex(q=>q.t===4);
    const hit=ending(device);
    assert.equal(hit.reason,'descending_net_reappearance');
    assert.equal(hit.winnerSide,-side);
    assert.equal(hit.confidence,'low');
    assert.equal(hit.t,4.32);
    assert.equal(hit.evidence.closingSpeed,12.5);
    assert.equal(hit.evidence.eta,.16);
    assert.deepEqual(hit.evidence.rayIds,ball.filter(q=>q.t>=3.88).flatMap(q=>q.ids));
    assert.equal(ending(device,false).winnerSide,null);
    // A single reappearance is insufficient on every prefix.
    for(let n=i+1;n<ball.length;n++) assert.equal(netApproach(ball.slice(0,n),i),null);
  });

  test('missing or contradictory observations abstain, '+label,()=>{
    const device=scene(mount,side);
    const {ball}=observe(device);
    const i=ball.findIndex(q=>q.t===4);
    const reject=(change)=>{
      const copy=structuredClone(ball);
      change(copy);
      assert.equal(netApproach(copy,i),null);
    };
    reject(b=>{b[i].d=null;});
    reject(b=>{for(let j=i-3;j<i;j++) b[j].d=null;});
    reject(b=>{for(let j=i-6;j<i;j++) b[j].d=1;}); // receding
    reject(b=>{for(let j=i+1;j<=i+6;j++) b[j].v=.2-.01*(j-i);}); // over the tape
    reject(b=>{b[i+6].v=b[i+5].v+.005;}); // rising before the plane
    reject(b=>{b[i+6].v=Number.NaN;});
    reject(b=>{b[i+6].h=Number.NaN;});
    reject(b=>{b.at(-1).h*=-1;}); // opposite lateral edge
    reject(b=>{b.at(-1).v=b.at(-2).v+.01;}); // rising after the plane
    reject(b=>{b.at(-1).t+=.3;}); // second sighting arrives too late
    for(const f of device.frames) if(f.t>=4.16) f.candidates=[];
    assert.equal(ending(device).winnerSide,null); // silence never scores
  });

  test('a continuation on the other half cancels a suspected net drop, '+label,()=>{
    const other=scene(mount,-side);
    for(const [first,count] of [[204,1],[212,1],[230,2],[250,4]]) {
      const device=scene(mount,side);
      for(let j=0;j<count;j++){
        const frame=device.frames[first+j];
        frame.candidates=other.frames[110+j].candidates.map(r=>({
          ...r,readyAt:frame.readyAt,observationId:'continuation/'+j
        }));
      }
      // This covers the gap between the local reappearance check and
      // the general rally continuation window, starting at t=4.98.
      assert.equal(ending(device).winnerSide,null,'unexpected point at tick '+first);
    }
  });

  test('only an uncorroborated mono ray can remain in the gap, '+label,()=>{
    const device=scene(mount,side);
    const other=scene(mount,-side);
    function insert(tick,source){
      const frame=device.frames[tick];
      frame.candidates=other.frames[source].candidates.map(r=>({
        ...r,readyAt:frame.readyAt,observationId:tick+'/'+r.camera
      }));
    }
    insert(230,110);
    const one=ending(device);
    assert.equal(one.winnerSide,-side);
    assert.deepEqual(one.evidence.uncorroboratedOpposite,[device.frames[230].candidates[0].observationId]);
    insert(235,111); // confirmation exactly 100 ms later
    assert.equal(ending(device).winnerSide,null);
    device.frames[235].candidates=[];
    insert(230,194); // a stereo pair on the opposite side
    assert.equal(ending(device).winnerSide,null);
  });
}

// Two triangulated ticks, then only the camera yawed towards the ball
// sees it. The last approach is still above the lens but below the tape.
function shortTrack(mount,side,edge,height=0) {
  const cams=camerasForMount(mount).filter(c=>c.side===side);
  const frames=[];
  function add(t,d,z,both=false) {
    const xyz=[side*d,edge*.96,z];
    const candidates=cams.filter(c=>both||Math.sign(c.o[1])===edge).map(c=>{
      const ray=xyz.map((v,j)=>v-c.o[j]);
      return {side,camera:c.id,origin:c.o,direction:ray.map(v=>v/Math.hypot(...ray)),
        provenance:'input_ray',observationId:t+'/'+c.id,readyAt:t+.05,angularSigma:.0006};
    });
    frames.push({t,readyAt:t+.05,candidates});
  }
  for(let k=0;k<8;k++){
    const t=k*.02;
    add(t,2.1-11.5*t,.98+height-.65*t-4.905*t*t,k<2);
  }
  add(.38,.35,.18);
  add(.51,.43,.06);
  return observe({start:0,end:2,mountSide:mount,frames}).ball;
}

test('a short stereo approach needs a falling continuation near the same edge',()=>{
  for(const mount of [-1,1])for(const side of [-1,1])for(const edge of [-1,1]){
    const ball=shortTrack(mount,side,edge);
    assert.equal(ball.length,10);
    assert.equal(netApproach(ball,1),null);
    for(let n=2;n<ball.length;n++)assert.equal(shortStereoNet(ball.slice(0,n),1),null);
    const e=shortStereoNet(ball,1);
    assert.equal(e.reason,'short_stereo_net_drop');
    assert.equal(e.t,ball.at(-1).t);
    assert.equal(e.confidence,'low');
    assert.equal(e.winnerSide,-side);
    assert.ok(Math.abs(e.evidence.closingSpeed-11.5)<.6);
    assert.ok(e.evidence.projectedHeight<.825);
    assert.deepEqual(e.evidence.rayIds,ball.flatMap(q=>q.ids));
    assert.equal(shortStereoNet(shortTrack(mount,side,edge,.24),1),null);
  }
});

test('short stereo abstains on inconsistent bearings, missing depth or a crossing',()=>{
  const reject=change=>{
    const b=shortTrack(1,-1,1);
    change(b);
    assert.equal(shortStereoNet(b,1),null);
  };
  reject(b=>{b[0].d=null;});
  reject(b=>{b[0].d=1;});
  reject(b=>{b[1].h+=.1;}); // inconsistent lateral anchor
  reject(b=>{b[3].side=1;});
  reject(b=>{b[4].h+=.25;}); // jump across a track
  reject(b=>{b[5].v=NaN;});
  reject(b=>{b[7].v+=.1;}); // rising before the plane
  reject(b=>{b[8].h*=-1;});
  reject(b=>{b[9].v=b[8].v+.04;});
  reject(b=>{b[9].t+=.3;});
  reject(b=>{b.push({...b.at(-1),t:1,side:1});});
});
