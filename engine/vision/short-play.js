'use strict';
// Circumstantial endings for the estimated board. Positions are anonymous,
// so check reach at both ends without trusting a persistent player identity.
const n=x=>Math.round(x*1000)/1000;
const lateral=p=>p.d*Math.tan(p.h);
const distance=(f,x,d)=>Math.hypot(f.x-x,f.d-d);
const timeRange=(a,t,u)=>a.filter(q=>q.t>=t&&q.t<=u);
const median=a=>a.slice().sort((x,y)=>x-y)[Math.floor(a.length/2)];
const stereo=p=>p.d>0&&Number.isFinite(p.z);

// Two adjacent mono bearings can be indistinguishable at the bottom of
// a bounce. Only allow a tie within the combined calibration uncertainty
// of the same camera, followed by a measured rise in both stereo views.
function earlierTie(q,p,exit) {
  const [a]=q.rayEvidence??[],[b]=p.rayEvidence??[];
  if(q.ids.length!==1||p.ids.length!==1||!a||!b||a.camera!==b.camera||
    q.t>=p.t||p.t-q.t>.04||!exit.every(r=>r.v>p.v+.015&&r.z>.08))return false;
  const sigma=Math.hypot(a.angularSigma,b.angularSigma);
  return p.v-q.v<=Math.min(.003,sigma);
}

function pairs(poses,side,t,u) {
  return timeRange(poses,t,u).map(p=>({t:p.t,feet:p.feet.filter(f=>f.side===side)}))
    .filter(p=>p.feet.length===2);
}

function estimate(reason,p,proof,metrics,alternative) {
  return {reason,t:p.t,winnerSide:-p.side,confidence:'low',alternative,
    evidence:{rayIds:proof.flatMap(q=>q.ids),...metrics}};
}

// An incoming shot low and wide can outrun both defenders. Intersect the
// elevation minimum with the floor, then test against two or more actual
// stereo ranges on the rising branch. A player must run back to that corner
// from well in front of the bounce. An untracked interval alone says nothing.
function cornerChase(play,p,limit,poses) {
  if(limit<p.t+3||p.v>=-.06||Math.abs(p.h)<.25)return null;
  const range=(.76-.0325)/-Math.tan(p.v);
  const x=range*Math.sin(p.h),d=range*Math.cos(p.h);
  if(d<4.5||d>8.5||Math.abs(x)<2||Math.abs(x)>4.9)return null;
  const near=timeRange(play,p.t-.12,p.t+.14);
  const a=near[0],exit=near.filter(q=>q.t>p.t&&stereo(q));
  if(a===p||exit.length<2||near.some(q=>q.side!==p.side||q.v<p.v&&!earlierTie(q,p,exit))||
     Math.abs(a.h)<Math.abs(p.h)+.015)return null;
  const b=exit.at(-1),speed=(b.d-d)/(b.t-p.t);
  if(b.t-p.t<.035||b.z<.22||b.z>1.5||speed<5||speed>36||
     Math.abs(b.h)>Math.abs(p.h)-.04||
     exit.some(q=>Math.abs(lateral(q)-x)>.9||q.d<d-.25))return null;
  const incoming=timeRange(play,p.t-.75,p.t-.1).filter(q=>q.side===-p.side&&
    q.h*x>0&&Math.abs(q.h)>Math.abs(a.h)&&q.v>0);
  const later=timeRange(play,p.t+.15,p.t+3);
  if(!incoming.length||later.length>=3||later.some(stereo))return null;

  const before=pairs(poses,p.side,p.t-.25,p.t+.2);
  if(before.length<2||before.some(q=>q.feet.some(f=>distance(f,x,d)<1.8)))return null;
  const depths=rows=>rows.flatMap(({t,feet})=>{
    const wing=feet.filter(f=>f.x*x>0&&Math.abs(f.x-x)<1.5);
    return wing.length===1?[{t,d:wing[0].d}]:[];
  });
  const start=depths(before),chase=depths(pairs(poses,p.side,p.t+.55,p.t+1.35));
  const finish=depths(pairs(poses,p.side,p.t+1.45,p.t+2.4));
  if(start.length<2||chase.length<3||finish.length<3)return null;
  const [from,to,back]=[start,chase,finish].map(rows=>median(rows.map(q=>q.d)));
  if(d-from<1.8||to-from<1.5||Math.abs(to-d)>1.3||back<d+.5)return null;
  return estimate('wide_bounce_then_chase',p,[incoming.at(-1),...near],
    {floorXY:[x,d].map(n),exitSpeed:n(speed),chaseDepths:[from,to,back].map(n),
      poseTimes:[...start,...chase,...finish].map(q=>q.t)},
    'unseen_return_or_glass');
}

// A loose ball struck across one's own half may reach the partner instead
// of clearing the net. Require a fast lateral sweep with stereo support at
// centre, a nearby player at either end and a later slow pass back between
// the two teammates. Neither an isolated cross-court shot nor a collection
// of a spare ball is enough.
function sweepBefore(play,p,poses) {
  const prior=timeRange(play,p.t-3,p.t-.4);
  if(prior.filter(q=>q.side!==p.side).length>=3)return null;
  // Split a short reacquisition of another object off a continuous sweep.
  const arcs=[];
  for(const q of prior){
    if(q.side!==p.side)continue;
    const prev=arcs.at(-1)?.at(-1);
    if(!prev||q.t-prev.t>.15||(q.h-prev.h)*Math.sign(p.h)<-.045)arcs.push([]);
    arcs.at(-1).push(q);
  }
  const arc=arcs.find(g=>g.filter(stereo).length>=6);
  // A short, almost stationary mono reflection can appear while a
  // player collects the ball. Veto a second arc with range or motion.
  const reflection=g=>g.at(-1).t-g[0].t<=.12&&g.every(q=>q.ids.length===1&&q.d==null&&
    Math.hypot(q.h-g[0].h,q.v-g[0].v)<.08);
  if(!arc||arcs.some(g=>g!==arc&&g.length>=4&&!reflection(g)))return null;
  const centre=arc.filter(stereo);
  const first=arc[0],last=arc.at(-1),dt=last.t-first.t;
  if(dt<.2||dt>1.3||first.h*last.h>=0||last.h*p.h<=0)return null;
  const d=median(centre.map(q=>q.d));
  if(d<1.2||d>5.5||centre.some(q=>Math.abs(q.d-d)>.75||q.z<.25||q.z>3.5))return null;
  const x0=d*Math.tan(first.h),x1=d*Math.tan(last.h);
  const speed=Math.abs(x1-x0)/dt;
  if(Math.abs(x1-x0)<2.5||speed<3||speed>18||Math.max(Math.abs(x0),Math.abs(x1))>5)return null;
  const reach=(t,x)=>pairs(poses,p.side,t-.35,t+.6)
    .find(q=>q.feet.some(f=>distance(f,x,d)<1.5));
  const source=reach(first.t,x0),target=reach(last.t,x1);
  if(!source||!target)return null;
  return {arc,last,x0,x1,d,poseTimes:[source.t,target.t]};
}

// A single noisy stereo range at either end can tilt an endpoint chord.
// Fit horizontal motion and gravity-corrected height over the whole pass,
// checking every observation, including the two endpoints, against the fit.
function consistentPass(pass) {
  const mean=f=>pass.reduce((s,q)=>s+f(q),0)/pass.length;
  const t0=mean(q=>q.t),dt=q=>q.t-t0,variance=mean(q=>dt(q)**2);
  const residual=f=>{
    const intercept=mean(f),speed=mean(q=>dt(q)*f(q))/variance;
    return q=>f(q)-intercept-speed*dt(q);
  };
  const dx=residual(lateral),dd=residual(q=>q.d),dz=residual(q=>q.z+4.905*dt(q)**2);
  return pass.every(q=>Math.hypot(dx(q),dd(q))<=.55&&Math.abs(dz(q))<=.2);
}

function lateralLoss(play,p,limit,poses) {
  if(!stereo(p)||p.z<-.1||p.z>.18||p.d<1||p.d>5||limit<p.t+2.6)return null;
  const arc=timeRange(play,p.t,p.t+1.25).filter(q=>q.side===p.side&&stereo(q));
  const end=arc.find(q=>q.t-p.t>.5&&q.z<.32);
  if(!end||limit<end.t+1.6||end.d-p.d<1||Math.abs(lateral(end)-lateral(p))<.6)return null;
  const pass=arc.slice(0,arc.indexOf(end)+1);
  if(pass.length<12||pass.some((q,i)=>i&&q.t-pass[i-1].t>.1))return null;
  const peak=Math.max(...pass.map(q=>q.z));
  const dt=end.t-p.t,dx=lateral(end)-lateral(p),dd=end.d-p.d;
  if(peak<.75||peak>1.8||Math.hypot(dx,dd)/dt>7||dx*p.h>=0)return null;
  // Reject stitched arcs and quick exchanges crossing the net.
  if(!consistentPass(pass))return null;
  const after=timeRange(play,p.t,end.t+1.6);
  if(after.filter(q=>q.side!==p.side||q.t>end.t+.15&&q.d>0&&q.d<5).length>=3)return null;
  const sweep=sweepBefore(play,p,poses);
  if(!sweep||sweep.last.t+1>p.t)return null;

  const near=(q,f)=>distance(f,lateral(q),q.d)<1.25;
  const from=pairs(poses,p.side,p.t-.25,p.t+.25);
  const to=pairs(poses,p.side,end.t-.2,end.t+.2);
  // One partner is close enough to start the pass. The other receives
  // it while retreating and continues towards the service line.
  const sender=f=>f.x*p.h>0;
  const sent=from.find(q=>q.feet.some(f=>sender(f)&&near(p,f)));
  const received=to.find(q=>q.feet.some(f=>!sender(f)&&near(end,f)));
  const retreat=pairs(poses,p.side,end.t+.8,end.t+1.6).find(q=>
    q.feet.some(f=>!sender(f)&&f.d>end.d+1));
  if(!sent||!received||!retreat)return null;
  return estimate('lateral_flight_then_retrieval',sweep.last,[...sweep.arc,...pass],
    {sweepX:[sweep.x0,sweep.x1].map(n),depth:n(sweep.d),passStart:p.t,passEnd:end.t,
      passSpeed:n(Math.hypot(dx,dd)/dt),poseTimes:[...sweep.poseTimes,sent.t,received.t,retreat.t]},
    'unseen_out_or_spare_ball');
}

function shortPlayEndings(play,serve,limit,poses=[]) {
  play=play.filter(p=>p.t>=serve.start&&p.t<limit);
  const endings=[];
  for(const p of play){
    if(p.t-serve.start<1.1)continue;
    const e=cornerChase(play,p,limit,poses)??lateralLoss(play,p,limit,poses);
    if(e&&!endings.some(q=>q.reason===e.reason&&Math.abs(q.t-e.t)<.4))endings.push(e);
  }
  return endings;
}

module.exports={shortPlayEndings};
