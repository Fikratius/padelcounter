'use strict';
const {shortStereoNet,projectedTape}=require('./net-approach');
// Experimental geometry on measured rays. Every rule below depends on an
// unverified contact or identity and may only feed the estimated board.
const n = x => Math.round(x*1000)/1000;
const elapsed = a => a.at(-1).t-a[0].t;
const median = a => a.slice().sort((x,y) => x-y)[Math.floor(a.length/2)];
const minV = a => a.reduce((p,q) => q.v<p.v?q:p);
const peakV = a => Math.max(...a.map(q=>q.v));
const lateral = p => Math.abs(p.h);
const heightAtWall = p => .76 + 4.9675*Math.tan(p.v)/Math.sin(lateral(p));

function hypothesis(reason, p, winnerSide, proof, alternative, metrics) {
  return {reason, winnerSide, t:p.t, confidence:'low', alternative,
    evidence:{rayIds:proof.flatMap(q=>q.ids),...metrics}};
}

function runs(play) {
  const groups=[];
  for(const p of play){
    const g=groups.at(-1),q=g?.at(-1);
    // Break a slow arc at a sudden angular jump when the detector
    // reacquires a different object, even on the same side of the net.
    // At 50 Hz one lost frame produces exactly 40 ms. Permit that
    // displacement regardless of floating-point clock origin.
    const jump=g?.length>=4&&p.t-q.t<.04-1e-8&&
      Math.abs(p.h-q.h)>.05+2*Math.abs(q.h-g.at(-3).h);
    if(!q||p.side!==q.side||p.t-q.t>.125||
       jump||Math.hypot(p.h-q.h,p.v-q.v)>.4) groups.push([]);
    groups.at(-1).push(p);
  }
  return groups;
}

// Seen from below the tape, two ground contacts produce two minima in
// elevation. Require a rise and a fall between them and an exit on the
// same side. Do not join the launch and a return across a long occlusion.
function twoBounces(group) {
  if(group.length<10||elapsed(group)<.32)return null;
  const lows=group.filter(p=>{
    if(p.v>-.06||p.z!=null&&p.z>.24)return false;
    const around=group.filter(q=>Math.abs(p.t-q.t)<.125);
    return minV(around)===p;
  });
  for(const b of lows)for(const a of lows){
    const dt=b.t-a.t;
    if(dt<.27||dt>1.25)continue;
    const before=group.filter(q=>a.t-q.t<=.18&&q.t<a.t);
    const after=group.filter(q=>q.t-b.t<=.18&&q.t>b.t);
    const arc=group.filter(q=>q.t>=a.t&&q.t<=b.t);
    if(before.length<2||after.length<2||arc.length<7||
       peakV(before)-a.v<.018||peakV(after)-b.v<.0075)continue;
    const rise=peakV(arc)-Math.max(a.v,b.v);
    // At 400 px focal length these angular thresholds correspond to
    // about 8 px above the troughs and 3 px of measured exit motion.
    if(rise<.02||peakV(arc)>.23||Math.abs(a.h-b.h)>.65)continue;
    const middle=arc.filter(q=>q.t>a.t+.2*dt&&q.t<b.t-.2*dt);
    if(middle.length<3||median(middle.map(q=>q.v))<Math.max(a.v,b.v)+rise*.5)continue;
    return hypothesis('two_low_turns',b,-b.side,[...before,...arc,...after],
      'racket_or_track_switch',{first:a.t,interval:n(dt),angularRise:n(rise)});
  }
  return null;
}

function sideFlight(g,p) {
 // At a proposed side contact, horizontal range to the side plane is
 // fixed. Solve each branch for 3D velocity using bearing ratios,
 // linear drag and gravity, eliminating the longitudinal and vertical
 // velocity terms from the normal equations.
 const coord=q=>[1/Math.tan(Math.abs(q.h)),Math.tan(q.v)/Math.abs(Math.sin(q.h))];
 const initial=coord(p), k=.225, edge=4.9675;
 const rows=g.map(q=>{
   const dt=q.t-p.t, s=-Math.expm1(-k*dt)/k, uv=coord(q);
   const target=uv.map((x,j)=>((x-initial[j])*edge+(j===1?9.81*(dt-s)/k:0))/s);
   return {s,uv,target};
 });
 const sum=fn=>rows.reduce((r,x)=>r+fn(x)*x.s*x.s,0);
 const mean=fn=>sum(fn)/sum(()=>1);
 const centre=[0,1].map(j=>mean(r=>r.uv[j]));
 const top=sum(r=>centre.reduce((v,c,j)=>v+(c-r.uv[j])*r.target[j],0));
 const bot=sum(r=>centre.reduce((v,c,j)=>v+(c-r.uv[j])**2,0));
 if(bot<1e-8)return null;
 const vx=top/bot;
 const [vd,vz]=centre.map((c,j)=>mean(r=>r.target[j])+vx*c);
 const error=Math.sqrt(rows.reduce((acc,r)=>acc+r.s**2*((vd-vx*r.uv[0]-r.target[0])**2+(vz-vx*r.uv[1]-r.target[1])**2),0)/rows.length);
 return {vx,vd,vz,error};
}

// The azimuth can remain monotone when a player hits down the line.
// Require opposite transverse velocities, loss of energy, descending
// motion on both sides and a later lower elevation on the same side.
function wallImpact(group) {
  let best=null, cost=Infinity;
  for(const p of group){
    const height=heightAtWall(p);
    if(lateral(p)<.5||lateral(p)>1.24||height<.3||height>3.5)continue;
    const before=group.filter(q=>q.t<p.t&&p.t-q.t<.2);
    const after=group.filter(q=>q.t>p.t&&q.t-p.t<.2);
    if(before.length<5||after.length<5||elapsed(before)<.095||elapsed(after)<.095||
       [...before,...after].some(q=>q.h*p.h<=0)||p.v-minV(after).v<.04)continue;
    const a=sideFlight(before,p), b=sideFlight(after,p);
    if(!a||!b||a.vx<=2||b.vx>=-1||a.vz>=-.6||b.vz>=-.4||
       a.vd<2||b.vd<0||a.error>.06||b.error>.06)continue;
    const speed=v=>Math.hypot(v.vx,v.vd,v.vz);
    const retention=speed(b)/speed(a);
    if(speed(a)>40||retention<.28||retention>1||-b.vx/a.vx>1.2)continue;
    if(a.error+b.error>=cost)continue;
    cost=a.error+b.error;
    best=hypothesis('side_before_floor',p,p.side,[...before,p,...after],
      'racket_or_projection',{wallHeight:n(height),vx:[n(a.vx),n(b.vx)],
        vz:[n(a.vz),n(b.vz)],retention:n(retention),fitError:n(cost)});
  }
  return best;
}

// A wide incoming shot can hit the side before falling to the floor.
// Evaluate height at the side plane only when the horizontal bearing turns
// inwards. A mere low, wide observation is not a wall impact.
function wideTurn(group) {
  if(group.length<9||elapsed(group)<.26)return null;
  for(let i=3;i<group.length-3;i++){
    const p=group[i];
    if(lateral(p)<.53||lateral(p)>1.24)continue;
    const left=group.slice(0,i).filter(q=>p.t-q.t<=.24);
    const right=group.slice(i+1).filter(q=>q.t-p.t<=.28);
    if(left.length<3||right.length<3)continue;
    const a=left[0], b=right.at(-1);
    if(p.t-a.t<.08||b.t-p.t<.08)continue;
    const h=heightAtWall(p);
    const pre=(lateral(p)-lateral(a))/(p.t-a.t);
    const post=(lateral(p)-lateral(b))/(b.t-p.t);
    if(h<.28||h>3.5||Math.abs(pre)>.85||post<.55||pre+post<.65||
       a.v-p.v<.055||p.v-minV(right).v<.04||lateral(p)-lateral(b)<.12||
       [...left,...right].some(q=>q.h*p.h<0)||minV(left).v<p.v-.02)continue;
    return hypothesis('side_before_floor',p,p.side,[...left,p,...right],
      'volley_or_projection',{wallHeight:n(h),azimuthRateChange:n(pre+post)});
  }
  return null;
}

function railDepth(depart,reach,sign){
  const origin=depart[0].t;
  const scale=p=>-Math.expm1(-.225*(p.t-origin))/.225;
  // With linear drag the two horizontal coordinates are affine in
  // scale(t). Azimuth on both halves fixes the trajectory up to scale.
  // Normalise the forward velocity to 1, then recover metric scale
  // from the median launch disparity. Avoid tan() at grazing angles.
  const system=Array.from({length:3},()=>[0,0,0,0]);
  for(const p of [...depart,...reach]){
    const q=scale(p),c=Math.cos(p.h);
    const s=sign*Math.sin(p.h)*(p.side===depart[0].side?-1:1);
    const row=[c,c*q,s,s*q];
    for(let i=0;i<3;i++)for(let j=0;j<4;j++)system[i][j]+=row[i]*row[j];
  }
  for(let i=0;i<3;i++){
    const d=system[i][i];
    if(d<1e-6)return null;
    system[i]=system[i].map(x=>x/d);
    for(let j=0;j<3;j++)if(i!==j){
      const f=system[j][i];
      system[j]=system[j].map((x,k)=>x-f*system[i][k]);
    }
  }
  const [offset,slope,cross]=system.map(r=>r[3]);
  if(cross<=scale(depart.at(-1))||cross>=scale(reach[0])||slope<=0)return null;
  const speed=median(depart.map(p=>p.d/(cross-scale(p))));
  const atNet=(offset+slope*cross)*speed;
  if(!(speed>=6&&speed<=35))return null;
  const residuals=[...depart,...reach].map(p=>{
    const q=scale(p);
    return Math.abs(Math.atan2(offset+slope*q,Math.abs(q-cross))-sign*p.h);
  });
  if(median(residuals)>.04)return null;
  return {depth:(4.9675-atNet)/slope,slope,speed,atNet};
}

// Infer a likely mesh contact on the second attempt. On the serving
// half stereo constrains the ground-track line. Extend that line only to
// the sideline and check the opposite view for a low outward flight near
// that bearing. Both glass and a legal return remain possible.
function wideSecondServe(play,serve) {
  if(serve.attempts?.length!==2)return null;
  const depart=play.filter(p=>p.t<=serve.observedUntil+.35&&p.side===serve.side&&p.d>1);
  const reach=play.filter(p=>p.side!==serve.side&&p.t-serve.start<1.38);
  if(depart.length<5||reach.length<5||elapsed(reach)<.09)return null;
  const sign=-Math.sign(serve.serverX);
  const fit=railDepth(depart,reach,sign);
  if(!fit||fit.slope<.13||fit.slope>1.5)return null;
  const {depth}=fit;
  const tail=reach.slice(-3), last=minV(tail);
  if(depth<=0||depth>=6||last.v>-.05||peakV(reach)-last.v<.12||
     tail.some(p=>p.h*sign<.63)||reach.at(-1).t-last.t>.06)return null;
  const sideDepth=4.9675/Math.tan(lateral(last));
  if(sideDepth>=6||Math.abs(sideDepth-depth)>1.35||heightAtWall(last)>.5)return null;
  return hypothesis('second_serve_towards_fence',last,-serve.side,[...depart,...reach],
    'glass_or_unseen_return',{lineDepth:n(depth),bearingDepth:n(sideDepth),attempts:2});
}

// For a shot at the feet near a side wall, the height assuming contact
// with the wall is a lower bound. Check for the subsequent low descent
// deeper on the same half and exclude any intervening observed return.
function floorAndChase(group,play) {
  if(group.length<6||elapsed(group)<.12)return null;
  const p=minV(group), a=group[0];
  if(lateral(p)<.52||lateral(p)>1.05||a.v-p.v<.14||p.v>-.08||
     p.t-a.t<.1||heightAtWall(p)>.2||heightAtWall(p)<-.45)return null;
  const after=play.filter(q=>q.t>p.t&&q.t-p.t<1.6);
  if(after.length<8||after.some(q=>q.side!==p.side)||peakV(after)-p.v<.13)return null;
  // Depth from a 12 cm baseline is unstable at the back. A nearby
  // cluster gives the range for a single low ray if stereo drops out.
  for(const arc of runs(after)){
    if(arc.length<6||elapsed(arc)<.18)continue;
    const low=minV(arc);
    if(low.t-p.t<=.35||low.t-p.t>=1.5||low.t-arc[0].t<.14)continue;
    const ranges=arc.filter(q=>Math.abs(q.t-low.t)<.3&&q.d>0).map(q=>q.d);
    const depth=median(ranges);
    if(ranges.length<3||depth<=6||.76+depth*Math.tan(low.v)/Math.cos(low.h)>.24||
       !arc.some(q=>q.t<low.t&&q.d>5&&q.z>.65))continue;
    return hypothesis('low_turn_then_deep_descent',low,-p.side,[...group,...after],
      'short_return_not_seen',{first:p.t,wallHeight:n(heightAtWall(p)),lastDepth:n(depth)});
  }
  return null;
}

// When the housing itself hides the final centimetres, use a measured
// closing approach and a declining elevation through the optical centre.
// The missing continuation alone never triggers this rule.
function lowNetExit(group) {
  if(group.length<6||elapsed(group)<.12)return null;
  const p=group.at(-1), a=group[0];
  // Even the maximum possible height at the court edge is below
  // clearance for a 65 mm ball. Bound positive elevations conservatively.
  const upper=.76+5.1*Math.max(0,Math.tan(p.v))/Math.sin(lateral(p));
  if(lateral(p)<1.07||upper>=.88+.0325||a.v-p.v<.16||a.h*p.h<0||
     lateral(p)-lateral(a)<.43||p.t-a.t>.7)return null;
  const closing=group.slice(-5);
  if(closing.some((q,i)=>i&&(q.v>closing[i-1].v+.025||
     lateral(q)<lateral(closing[i-1])-.035)))return null;
  return hypothesis('low_net_exit',p,-p.side,group,'unseen_crossing',
    {finalBearing:n(lateral(p)),elevation:n(p.v),heightBound:n(upper),drop:n(a.v-p.v)});
}

// A steep descent ends at floor elevation, then the still departing ball
// rises deeper into the court. A reversal at the seam is ambiguous. Require
// range support on both sides of the minimum and reject an observed return.
function deepFloor(group) {
  if(group.length<15||elapsed(group)<.36)return null;
  const p=minV(group);
  const before=group.filter(q=>q.t<p.t&&p.t-q.t<.34&&q.d>0);
  const after=group.filter(q=>q.t>p.t&&q.t-p.t<.34&&q.d>0);
  if(before.length<6||after.length<6||elapsed(before)<.15||elapsed(after)<.13||
     p.v>-.05||peakV(before)<.16||peakV(after)<.055)return null;
  const around=[...before,...after].filter(q=>Math.abs(p.t-q.t)<.13);
  if(around.length<4)return null;
  const depth=median(around.map(q=>q.d));
  // Intersect measured slopes outside the blurred minimum. The floor
  // turn can be missed even when all adjacent frames were delivered.
  const trend=arc=>{
    const rows=arc.filter(q=>Math.abs(q.t-p.t)>.04&&Math.abs(q.t-p.t)<.18);
    if(rows.length<3)return null;
    const t=rows.reduce((r,q)=>r+(q.t-p.t),0)/rows.length;
    const v=rows.reduce((r,q)=>r+q.v,0)/rows.length;
    const slope=rows.reduce((r,q)=>r+(q.t-p.t-t)*(q.v-v),0)/
      rows.reduce((r,q)=>r+(q.t-p.t-t)**2,0);
    return {slope,at:v-t*slope};
  };
  const left=trend(before),right=trend(after);
  if(!left||!right||left.slope>=-.3||right.slope<=.2)return null;
  const dt=(right.at-left.at)/(left.slope-right.slope);
  if(Math.abs(dt)>.045)return null;
  const turn=left.at+dt*left.slope;
  const height=.76+depth*Math.tan(turn)/Math.cos(p.h);
  const entry=median(before.slice(0,5).map(q=>q.d));
  const exit=median(after.slice(-9).map(q=>q.d));
  if(depth<7||depth>9.35||height<-.12||height>.25||
     entry>depth-.5||exit<depth||exit-entry<1||exit>10.5||
     Math.abs(before[0].h-after.at(-1).h)>.35)return null;
  return hypothesis('deep_floor_no_return',p,-p.side,[...before,p,...after],
    'unseen_return_or_glass',{depths:[entry,depth,exit].map(n),height:n(height)});
}

// Model axial range and height versus drag-adjusted time from the two
// cameras. Compare the projected end-plane height to the radius of a ball.
// The back wall is not itself visible during every contact.
function incomingWall(group) {
  const end=group.at(-1);
  const arc=group.filter(q=>end.t-q.t<.45&&q.d>0&&q.d<11&&Number.isFinite(q.z));
  if(arc.length<8||elapsed(arc)<.18||arc.at(-1).d<6||
     arc.at(-1).d-arc[0].d<2||end.t-arc.at(-1).t>.08)return null;
  const k=.225, edge=9.9675;
  const dt=arc.map(q=>q.t-end.t),s=dt.map(t=>-Math.expm1(-k*t)/k);
  const gravity=dt.map((t,i)=>9.81*(t-s[i])/k);
  // Fit range and both angles jointly. After correcting for gravity,
  // lateral position and height are affine in s. Eliminate their slopes
  // and intercepts before solving the two remaining range parameters.
  const sum=fn=>arc.reduce((a,p,i)=>a+fn(i),0);
  const m=sum(i=>s[i])/s.length,xx=sum(i=>(s[i]-m)**2);
  function line(y){
    const b=sum(i=>(s[i]-m)*y[i])/xx;
    const a=sum(i=>y[i])/s.length-m*b;
    const r=y.map((v,i)=>v-a-b*s[i]);
    return {speed:b,intercept:a,r,error:median(r.map(Math.abs))};
  }
  const h=arc.map(p=>Math.tan(p.h)),v=arc.map(p=>Math.tan(p.v)/Math.cos(p.h));
  const rangeSigma=Math.max(.05,.006*median(arc.map(p=>p.d))**2);
  const rows=arc.map((p,i)=>[1,s[i],p.d,rangeSigma]);
  for(const slope of [v,h]){
    const u=line(slope).r,w=line(slope.map((a,i)=>s[i]*a)).r;
    const g=line(gravity).r;
    arc.forEach((p,i)=>rows.push([u[i],w[i],slope===v?-g[i]:0,.0015*p.d]));
  }
  const dot=(i,j)=>rows.reduce((r,p)=>r+p[i]*p[j]/p[3]**2,0);
  const a=dot(0,0),b=dot(0,1),c=dot(1,1),e=dot(0,2),f=dot(1,2),det=a*c-b*b;
  if(!(det>0))return null;
  const d={intercept:(c*e-b*f)/det,speed:(a*f-b*e)/det};
  const ranges=s.map(t=>d.intercept+t*d.speed);
  d.error=median(arc.map((p,i)=>Math.abs(p.d-ranges[i])));
  const z=line(arc.map((p,i)=>.76+v[i]*ranges[i]+gravity[i]));
  const x=line(arc.map((p,i)=>h[i]*ranges[i]));
  if(d.speed<5||d.speed>37||d.error>.4||z.speed>-.7||z.error>.12||x.error>.18)return null;
  const q=(edge-d.intercept)/d.speed;
  const eta=-Math.log1p(-k*q)/k;
  const height=z.intercept+q*z.speed-9.81*(eta-q)/k;
  const lateral=x.intercept+q*x.speed;
  if(!(eta>=0&&eta<.23&&height>3*.0325&&height<3&&Math.abs(lateral)<4.8))return null;
  return {arc,height,eta,lateral,speed:d.speed,depthError:d.error};
}

function backGlass(group,play) {
  const p=group.at(-1),fit=incomingWall(group);
  if(!fit)return null;
  const later=play.filter(q=>q.t>p.t&&q.t<=p.t+fit.eta+.44);
  if(later.some(q=>q.side!==p.side))return null;
  const post=later.filter(q=>q.d>0);
  if(post.length<6||elapsed(post)<.12||post[0].t<p.t+fit.eta-.05||
     post[0].t>p.t+fit.eta+.25)return null;
  const first=median(post.slice(0,3).map(q=>q.d));
  const last=median(post.slice(-3).map(q=>q.d));
  if(first<7.2||first>10.7||first-last<.55||last<4||
     Math.abs(post[0].d*Math.tan(post[0].h)-fit.lateral)>1)return null;
  // A tracked drive back towards the net may be a live return. Slow
  // movement near the back wall can instead be retrieval of the ball.
  if(play.some(q=>q.t>post[0].t&&q.t-post[0].t<=2.5&&
       (q.side!==p.side||q.d>0&&q.d<3.5)))return null;
  return hypothesis('back_glass_before_floor',post[0],p.side,[...fit.arc,...post],
    'unseen_floor_or_racket',{projectedHeight:n(fit.height),eta:n(fit.eta),
      approachSpeed:n(fit.speed),depthError:n(fit.depthError),reboundDepths:[n(first),n(last)]});
}

function flightEndings(play,serve,limit) {
  const candidates=[];
  function offer(e,wait,tail){
    if(!e||limit<e.t+wait)return;
    const later=play.filter(q=>q.t>e.t&&q.t<=e.t+wait);
    // A group of rays on the opposite half or an extended continuation
    // cannot be explained by the local rebound.
    const side=play.find(q=>q.t===e.t).side;
    const continuation=later.filter(q=>q.side!==side||q.t>e.t+tail);
    if(continuation.length>=3){
      // Exclude short unpaired highlights with little angular motion,
      // but retain any continuation with stereo support.
      if(e.reason!=='two_low_turns'||continuation.some(p=>p.d!=null)||
         continuation.length>=7||continuation.some(p=>
           Math.hypot(p.h-continuation[0].h,p.v-continuation[0].v)>.08))return;
    }
    if(!candidates.some(x=>x.reason===e.reason&&Math.abs(x.t-e.t)<.4))candidates.push(e);
  }
  const fault=wideSecondServe(play,serve);
  if(fault){
    // Reject a tracked return. Short, deep isolated motion near the
    // server can also be the racket or a spare ball during the reset.
    const next=play.filter(p=>p.t>fault.t+.08&&p.t<=fault.t+2.6);
    if(limit>=fault.t+2.6&&!next.some(p=>p.side!==serve.side||p.d!=null&&p.d<5))
      candidates.push(fault);
  }
  for(let i=0;i<play.length;i++){
    if(play[i].t-serve.start>=1.1)offer(shortStereoNet(play,i),1.4,0);
  }
  for(const g of runs(play)){
    if(g[0].t-serve.start<1.05)continue;
    // Two witnessed low turns with rebound need only a short check
    // against a continuing rally, unlike a single ambiguous reversal.
    offer(twoBounces(g),1.25,.4);
    // A single bounce followed by a missing return is ambiguous. Wait
    // through a slow lob and the next attack before accepting a reset.
    offer(deepFloor(g),5,.6);
    offer(backGlass(g,play),2.5,2.5);
    offer(wallImpact(g)??wideTurn(g),3,1.25);
    offer(floorAndChase(g,play),2.3,.65);
    offer(lowNetExit(g),3,.35);
    offer(projectedTape(g,play,limit),3,0);
  }
  return candidates;
}

module.exports={runs,twoBounces,wideTurn,wallImpact,wideSecondServe,floorAndChase,
  lowNetExit,deepFloor,incomingWall,backGlass,flightEndings};
