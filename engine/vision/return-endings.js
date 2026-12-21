'use strict';
// Extra hypotheses for the estimated board. Positions help disambiguate a
// chase after a crossing, but cannot certify a contact inside an occlusion.
const {runs,backGlass}=require('./flight-endings');
const n=x=>Math.round(x*1000)/1000;
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const median=a=>a.slice().sort((x,y)=>x-y)[Math.floor(a.length/2)];
const span=a=>a.at(-1).t-a[0].t;
const lateral=p=>p.d*Math.tan(p.h);
const ids=a=>a.flatMap(p=>p.ids);

// Keep every stereo pair and every sustained observation. An isolated
// opposite-side highlight bracketed by deep stereo measurements would
// require crossing the net twice. Allow 55 m/s and a metre of range error
// on EACH leg before disregarding it for the wall continuation check.
function reflectionBracket(p,i,play){
  if(p.d!=null||p.ids.length!==1)return;
  const bracket=[];
  for(const step of [-1,1]){
    let q=play[i+step];
    if(!q||q.side===p.side)return;
    // One missing camera can leave a mono sample just inside a stereo
    // bracket. Count the entire elapsed time from the actual range fix.
    if(q.d==null){
      const next=play[i+2*step];
      if(q.ids.length!==1||!next||next.side!==q.side||
         Math.abs(next.t-q.t)>.04||Math.hypot(next.h-q.h,next.v-q.v)>.04)return;
      bracket.push(q);
      q=next;
    }
    const dt=Math.abs(q.t-p.t);
    if(!(dt<.12&&q.d>1+55*dt))return;
    bracket.push(q);
  }
  return bracket;
}

// With a short baseline, depth noise at the far wall can dominate the
// fit. Cross-check two projections holding out opposite endpoints. Each
// must pass the complete glass test and predict the withheld range.
function checkedWall(group,play){
  const end=group.at(-1),pairs=group.filter(p=>end.t-p.t<.45&&p.d>0&&p.d<11);
  if(pairs.length<12||span(pairs)<.3)return;
  function check(held){
    // Keep the original time boundary even when holding out the final pair.
    const reduced=group.map(p=>p===held?{...p,d:null,z:null}:p);
    const wall=backGlass(reduced,play);
    if(!wall)return;
    const {eta,approachSpeed,projectedHeight}=wall.evidence;
    const scale=t=>-Math.expm1(-.225*t)/.225;
    const depth=9.9675-approachSpeed*(scale(eta)-scale(held.t-end.t));
    if(projectedHeight>.3&&Math.abs(depth-held.d)<.8)return wall;
  }
  const a=check(pairs[0]),b=check(pairs.at(-1));
  if(!a||!b||a.t!==b.t||Math.abs(a.evidence.projectedHeight-b.evidence.projectedHeight)>.1||
     Math.abs(a.evidence.approachSpeed-b.evidence.approachSpeed)>1)return;
  a.evidence.rayIds=[...pairs[0].ids,...a.evidence.rayIds];
  a.evidence.crossCheckHeight=b.evidence.projectedHeight;
  return a;
}

// In the frame of a departing shot the incoming depth has opposite sign.
// Fit X, depth and gravity-corrected Z in drag-adjusted time. Test the
// resulting flight against bearings on BOTH halves, including mono rays.
function crossing(group,play){
  const end=group.at(-1);
  const from=group.filter(p=>end.t-p.t<=.35);
  const pairs=from.filter(p=>p.d>0);
  const to=play.filter(p=>p.t>end.t&&p.t<=end.t+.36);
  if(to.length<2||to.some(p=>p.side===end.side))return;
  const proof=from.concat(to), stereo=proof.filter(p=>p.d>0);
  // A range fix across the net can replace one lost launch pair only
  // when a sustained sweep is visible right up to the crossing.
  const split=pairs.length===3;
  if(split){
    if(stereo.length<4||from.length<9||span(from)<.16||span(pairs)<.035||
       pairs[0].d-pairs.at(-1).d<.5||Math.abs(end.h)-Math.abs(from[0].h)<.45||
       from.some((p,i)=>p.h*end.h<=0||i&&Math.abs(p.h)<Math.abs(from[i-1].h)-.025))return;
  }else if(pairs.length<4||span(pairs)<.055||pairs[0].d-pairs.at(-1).d<.65)return;
  const k=.225, scale=t=>-Math.expm1(-k*t)/k, fall=t=>9.81*(t-scale(t))/k;
  function line(points,coord){
    const times=points.map(p=>scale(p.t-end.t));
    const avg=mean(times),variance=mean(times.map(t=>(t-avg)**2));
    const y=mean(points.map(coord));
    const rate=mean(points.map((p,i)=>(times[i]-avg)*(coord(p)-y)))/variance;
    return t=>y+(scale(t)-avg)*rate;
  }
  const d=line(stereo,p=>p.side===end.side?p.d:-p.d);
  // Include off-axis mono bearings to constrain the lateral direction.
  const x=line(proof,p=>Math.abs(d(p.t-end.t))*Math.tan(p.h));
  const z=line(stereo,p=>p.z+fall(p.t-end.t));
  const speed=(d(0)-d(.1))/scale(.1);
  const dt=-Math.log1p(-k*d(0)/speed)/k;
  const height=z(dt)-fall(dt);
  if(!(speed>=6&&speed<=35&&dt>0&&dt<to[0].t-end.t&&
       height>=.96&&height<4&&Math.abs(x(dt))<4.9))return;
  const error=proof.map(p=>{
    const t=p.t-end.t, depth=Math.abs(d(t));
    // Perpendicular distance to a ray stays bounded at grazing angles.
    const along=depth*Math.cos(p.h)+x(t)*Math.sin(p.h);
    return Math.hypot(depth*Math.sin(p.h)-x(t)*Math.cos(p.h),
      along*Math.sin(p.v)-(z(t)-fall(t)-.76)*Math.cos(p.v));
  });
  if(median(error)>.15||Math.max(...error)>.6||
     stereo.some(p=>Math.abs(p.d-Math.abs(d(p.t-end.t)))>.8))return;
  if(split&&(median(error)>.09||Math.max(...error)>.35||
     stereo.some(p=>Math.abs(p.d-Math.abs(d(p.t-end.t)))>.2)))return;
  return {proof,to,side:end.side,evidence:{netHeight:n(height),speed:n(speed),
    medianError:n(median(error)),maxError:n(Math.max(...error))}};
}

function pairsAt(poses,side,start,end){
  return poses.filter(p=>p.t>=start&&p.t<=end)
    .map(p=>({t:p.t,feet:p.feet.filter(f=>f.side===side)}))
    .filter(p=>p.feet.length===2);
}

// A fast ball arrives within volley reach. During the subsequent dropout
// one opponent rushes into the side wall zone and stays deep, while BOTH
// receivers advance to the tape. This is circumstantial evidence of a
// passing return. The actual countershot and its outcome remain unseen.
function wideChase(flight,play,poses,limit){
  const {to,side,proof,evidence}=flight,p=to.at(-1);
  if(!(p.d>=1&&p.d<=5.5&&p.z>=.12&&p.z<=1.7)||limit<p.t+4.2)return;
  const tail=play.filter(q=>q.t>p.t&&q.t<=p.t+4);
  // Only short, slow movement near the advancing pair may be retrieval.
  if(tail.some(q=>q.t<p.t+3.5||q.side===side||q.d>2.5||
     Math.hypot(q.h-tail[0].h,q.v-tail[0].v)>.08))return;
  const reception=pairsAt(poses,-side,p.t-.3,p.t+.3);
  const reach=reception.filter(({feet})=>feet.every(f=>f.d>2.5)&&feet.some(f=>
    Math.hypot(f.x-lateral(p),f.d-p.d)<1.6));
  if(reach.length<2)return;
  const defenders=pairsAt(poses,side,p.t-.3,p.t+.3);
  const chase=pairsAt(poses,side,p.t+.5,p.t+2.2);
  if(defenders.length<2)return;
  for(const sign of [-1,1]){
    const wing=({feet})=>Math.max(...feet.map(f=>sign*f.x));
    const initial=median(defenders.map(wing));
    const wide=chase.filter(q=>wing(q)>4&&wing(q)>initial+1&&q.feet.every(f=>f.d>5));
    if(wide.length<3||span(wide)<.35)continue;
    const front=pairsAt(poses,-side,p.t+2.5,p.t+4).filter(q=>q.feet.every(f=>f.d<2.5));
    const back=pairsAt(poses,side,p.t+2.5,p.t+4).filter(q=>q.feet.every(f=>f.d>5.5));
    if(front.length<2||back.length<2)continue;
    const depth=rows=>median(rows.map(({feet})=>mean(feet.map(f=>f.d))));
    const advance=depth(reception)-depth(front);
    if(advance<1.5)continue;
    return {reason:'interception_then_wide_chase',t:wide[0].t,winnerSide:-side,
      confidence:'low',alternative:'unobserved_miss_or_live_exchange',
      evidence:{...evidence,rayIds:ids(proof),lastRay:p.t,advance:n(advance),
        defenderShift:n(median(wide.map(wing))-initial),chaseFrames:wide.length,
        poseTimes:[...new Set([...reach,...wide,...front,...back].map(q=>q.t))]}};
  }
}

// With only two low bearings, require a rising ball and a continuous
// retreat by a single defender past the projected floor position.
function trackedRetreat(poses,side,low,x,depth){
  const rows=pairsAt(poses,side,low.t-.4,low.t+.9);
  const path=[];
  for(const {t,feet} of rows){
    const wing=feet.filter(f=>f.x*x>0);
    if(wing.length!==1)return;
    const p=wing[0],prev=path.at(-1);
    if(prev&&(t-prev.t>.3||p.d<prev.d-.1||
       Math.hypot(p.x-prev.x,p.d-prev.d)>7*(t-prev.t)))return;
    path.push({t,...p});
  }
  if(path.length>=5&&path[0].t<low.t&&path[0].d<depth&&path.at(-1).d>depth+2&&
     path.some(p=>Math.abs(p.t-low.t)<.15&&Math.hypot(p.x-x,p.d-depth)<.7))
    return path.map(p=>p.t);
}

// A passing drive is followed by a low bearing on the receiving half.
// Intersect the ray with ball-centre height to bound the range. Require a
// defender near this location who then chases deeper on the same flank.
function lowChase(flight,play,poses,limit){
  const {to,side,proof,evidence}=flight,last=to.at(-1);
  const later=play.filter(p=>p.t>last.t&&p.t<=last.t+1.3);
  const arc=runs(later)[0];
  if(!arc||arc.length<2||arc[0].t-last.t<.15||
     arc.some(p=>p.side===side||p.v>-.1))return;
  const low=arc.reduce((a,b)=>a.v<b.v?a:b);
  const maxDepth=(.76-.0325)*Math.cos(low.h)/-Math.tan(low.v);
  const x=maxDepth*Math.tan(low.h), sign=Math.sign(x);
  if(maxDepth<1||maxDepth>6||Math.abs(x)>5||last.h*sign<=0||limit<low.t+3.2)return;
  let retreat=[];
  if(arc.length===2){
    if(to.length<3||proof.filter(p=>p.d>0).length<8||evidence.maxError>.15||
       span(arc)>.06||arc[1].v-arc[0].v<.008||Math.abs(arc[1].h-arc[0].h)>.035)return;
    retreat=trackedRetreat(poses,-side,low,x,maxDepth);
    if(!retreat)return;
  }
  const tail=play.filter(p=>p.t>arc.at(-1).t&&p.t<=low.t+3);
  // A short, nearly static mono highlight is not a tracked continuation.
  if(tail.some(p=>p.side===side||p.d!=null)||tail.length>=5||tail.some(p=>
    Math.hypot(p.h-tail[0].h,p.v-tail[0].v)>.06))return;
  // Without persistent player IDs a second defender already deep on
  // this flank can masquerade as the player who just chased the ball.
  const near=pairsAt(poses,-side,low.t-.4,low.t+.3).filter(q=>
    q.feet.some(f=>Math.hypot(f.x-x,f.d-maxDepth)<1.25)&&
    !q.feet.some(f=>sign*f.x>1&&f.d>maxDepth+2));
  const deep=pairsAt(poses,-side,low.t+.5,low.t+2).filter(q=>
    q.feet.some(f=>sign*f.x>1&&f.d>maxDepth+2));
  if(near.length<2||deep.length<3||span(deep)<.35)return;
  return {reason:'crossing_then_low_chase',t:low.t,winnerSide:side,
    confidence:'low',alternative:'short_return_or_track_switch',
    evidence:{...evidence,rayIds:ids(proof.concat(arc)),floorDepthBound:n(maxDepth),
      chaseFrames:deep.length,poseTimes:[...new Set([...near,...deep].map(q=>q.t).concat(retreat))]}};
}

function returnEndings(play,serve,limit,poses=[]){
  play=play.filter(p=>p.t>=serve.start&&p.t<limit);
  const candidates=[],brackets=new Map();
  play.forEach((p,i)=>{
    const bracket=reflectionBracket(p,i,play);
    if(bracket)brackets.set(p,bracket);
  });
  const clean=play.filter(p=>!brackets.has(p));
  for(const g of runs(play)){
    if(g[0].t-serve.start<1.1||g.length<4||limit-g.at(-1).t<2.5)continue;
    if(clean.length!==play.length){
      const wall=backGlass(g,clean)??checkedWall(g,clean);
      if(wall&&limit>=wall.t+2.7&&!backGlass(g,play)){
        const glints=[...brackets.keys()].filter(p=>p.t>g.at(-1).t&&p.t<=wall.t+2.5);
        if(glints.length){
          wall.evidence.ignoredRayIds=ids(glints);
          wall.evidence.bracketRayIds=glints.map(p=>ids(brackets.get(p)));
          candidates.push(wall);
        }
      }
    }
    const flight=crossing(g,play);
    if(!flight)continue;
    const ending=lowChase(flight,play,poses,limit)??wideChase(flight,play,poses,limit);
    if(ending)candidates.push(ending);
  }
  return candidates;
}

module.exports={returnEndings};
