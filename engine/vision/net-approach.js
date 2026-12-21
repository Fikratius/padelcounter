'use strict';
// Experimental low-confidence net hypothesis across loss of stereo.
// No generated rays. A mono observation below the optical centre while
// approaching the plane, followed by observed downward motion on the same
// side, is evidence of a possible net impact. A pause alone never suffices.
function netApproach(samples,i){
 const p=samples[i];
 if(!(p.d>0&&p.z>0&&p.z<1.1)||samples[i+1]?.d)return null;
 const past=samples.slice(0,i+1).filter(q=>q.t>=p.t-.25&&q.side===p.side&&q.d);
 if(past.length<5||p.t-past[0].t<.1)return null;
 const median=values=>values.sort((a,b)=>a-b)[Math.floor(values.length/2)];
 const speed=median(past.filter(q=>p.t-q.t>=.08).map(q=>(q.d-p.d)/(p.t-q.t)));
 const eta=p.d/speed;
 if(!(speed>5&&speed<35&&eta>0&&eta<=.2))return null;
 const residual=median(past.map(q=>Math.abs(q.d-p.d-speed*(p.t-q.t))));
 if(residual>.2)return null;
 const arrival=p.t+eta;
 const later=samples.slice(i+1).filter(q=>q.t<=arrival+.34);
 if(later.some(q=>q.side!==p.side||q.d&&q.d>p.d))return null;
 const approach=later.filter(q=>q.t<arrival);
 const last=approach.at(-1);
 // Require a descending ray shortly before the estimated plane crossing.
 // The camera is 0.76 m high and the lowest point of the tape is 0.825 m.
 if(approach.length<3||!Number.isFinite(last.v)||!Number.isFinite(last.h)||
    arrival-last.t>.06||last.v>=0||last.v>=p.v||
    last.v>=approach.at(-2).v||Math.abs(last.h)<=Math.abs(p.h))return null;
 const tail=later.filter(q=>q.t>arrival&&Math.abs(q.h)>1&&q.h*last.h>0&&q.v<-.3);
 if(tail.length<2||tail.at(-1).v>=tail[0].v||tail.at(-1).v-last.v>-.32)return null;
 // Bridge the interval before the main continuation check. Reject a
 // stereo crossing or two observations within the receiver's 100 ms
 // association horizon. Keep isolated monocular clutter in diagnostics.
 const end=tail.at(-1).t;
 const opposite=samples.filter(q=>q.t>end&&q.t<=end+.66&&q.side!==p.side);
 if(opposite.some((q,j)=>q.d!=null||q.ids.length>1||j>0&&q.t-opposite[j-1].t<=.100001))return null;
 const round=x=>Math.round(x*1000)/1000;
 return {reason:'descending_net_reappearance',winnerSide:-p.side,t:tail.at(-1).t,
  confidence:'low',alternative:'unobserved_contact_or_crossing',evidence:{
   rayIds:[...past,...approach,...tail].flatMap(q=>q.ids),
   uncorroboratedOpposite:opposite.flatMap(q=>q.ids),
   closingSpeed:round(speed),eta:round(eta),medianDepthResidual:round(residual),
   approachElevation:round(last.v),exitElevation:round(tail.at(-1).v)}};
}
// A much shorter stereo track can still constrain the lateral position of
// a nearly straight return. With the ball moving towards the side camera,
// its distance along the court is approximately x*cot(|h|). Use this only
// for the last fraction of the approach. A diagonal, a camera switch or an
// unseen volley can break the assumption, so this is always advisory.
function shortStereoNet(samples,i){
 const p=samples[i];
 if(!(p?.d>0&&p.d<4&&p.z>0&&p.z<1.4)||samples[i+1]?.d!=null)return null;
 const stereo=[p];
 for(let j=i-1;j>=0&&samples[j].side===p.side&&samples[j].d>0&&
     stereo[0].t-samples[j].t<=.06;j--)stereo.unshift(samples[j]);
 if(stereo.length<2||p.d>=stereo[0].d)return null;
 const sameEdge=q=>q.side===p.side&&Number.isFinite(q.h)&&Number.isFinite(q.v)&&q.h*p.h>0;
 if(!stereo.every(sameEdge))return null;
 const offsets=stereo.map(q=>q.d*Math.tan(Math.abs(q.h)));
 // At a grazing bearing only the camera yawed towards this sideline
 // remains in view. Its centre sits half a 12 cm baseline from midcourt.
 const x=offsets.reduce((sum,v)=>sum+v,0)/offsets.length-.06;
 if(!(x>.35&&x<4.96)||Math.max(...offsets)-Math.min(...offsets)>.12)return null;
 const depth=q=>x/Math.tan(Math.abs(q.h));
 const height=q=>.76+x*Math.tan(q.v)/Math.abs(Math.sin(q.h));
 const mono=[];
 for(let j=i+1;j<samples.length;j++){
  const q=samples[j], prev=mono.at(-1)??p;
  if(q.t-prev.t>.06)break;
  if(!sameEdge(q)||q.d!=null||q.ids.length!==1||q.t-p.t>.35||
     (mono.length&&Math.abs(q.h)<=Math.abs(prev.h)))return null;
  mono.push(q);
 }
 if(mono.length<4||Math.abs(height(mono[0])-p.z)>.15||
    depth(mono[0])>p.d+.1||depth(mono[0])<p.d-35*(mono[0].t-p.t)-.1)return null;
 const last=mono.at(-1);
 if(Math.abs(last.h)<1||Math.abs(last.h)-Math.abs(p.h)<.4)return null;
 const closing=mono.filter(q=>last.t-q.t<=.100001);
 if(closing.length<4||last.t-closing[0].t<.055)return null;
 // Fit depth against time-to-last-ray. Reject inconsistent angular
 // tracks and extrapolate only a short distance to the net.
 const dt=q=>last.t-q.t;
 const mean=fn=>closing.reduce((s,q)=>s+fn(q),0)/closing.length;
 const t0=mean(dt),d0=mean(depth);
 const speed=mean(q=>(dt(q)-t0)*(depth(q)-d0))/mean(q=>(dt(q)-t0)**2);
 const intercept=d0-speed*t0, eta=intercept/speed;
 if(!(speed>5&&speed<35&&eta>0&&eta<.085)||
    closing.some(q=>Math.abs(depth(q)-intercept-speed*dt(q))>.08))return null;
 const first=closing[0], drop=height(first)-height(last);
 const projected=height(last)-eta*drop/dt(first);
 // Even the lowest point on the tape is 0.825 m above the floor.
 // A falling ray may still be above the optical centre at stereo loss.
 if(drop<.05||height(last)>=height(closing.at(-2))||
    !(projected>.05&&projected<.825+.0325))return null;
 const arrival=last.t+eta;
 const tail=samples.slice(i+1+mono.length).filter(q=>q.t<=arrival+.48);
 if(tail.length<2||tail[0].t<=arrival||tail.at(-1).t-tail[0].t<.015||
    !tail.every(q=>sameEdge(q)&&Math.abs(q.h)>1&&q.v<-.3&&
      height(q)>-.25&&height(q)<.35)||
    tail.at(-1).v>=tail[0].v-.02)return null;
 const end=tail.at(-1).t;
 if(samples.some(q=>q.t>end&&q.t<=end+1.4&&q.side!==p.side))return null;
 const round=x=>Math.round(x*1000)/1000;
 return {reason:'short_stereo_net_drop',winnerSide:-p.side,t:end,
  confidence:'low',alternative:'lateral_motion_or_unseen_return',evidence:{
   rayIds:[...stereo,...mono,...tail].flatMap(q=>q.ids),
   cameraOffset:round(x),closingSpeed:round(speed),eta:round(eta),
   projectedHeight:round(projected),exitElevation:round(tail.at(-1).v)}};
}
// A fast descending diagonal close to the housing can disappear in the
// blind angle before impact. Unlike a constant-X estimate, fit the actual
// calibrated bearings through stereo loss. Compare two overlapping fits,
// which test stability but do not count as separate witnesses.
function projectedTape(group,play,limit){
 const last=group.at(-1),side=last.side;
 if(group.length<8||last.t+3>limit||Math.abs(last.h)<.6||last.d!=null)return null;
 const arc=group.filter(p=>last.t-p.t<=.22);
 const stereo=arc.filter(p=>p.d>0);
 if(stereo.length<3||stereo.at(-1).d>3||stereo[0].d-stereo.at(-1).d<.5||
    arc.some(p=>p.side!==side||p.h*last.h<=0)||Math.abs(last.h)-Math.abs(arc[0].h)<.18)return null;
 if(play.some(p=>p.t>last.t&&p.t<=last.t+3))return null;
 const {fitClosingRays}=require('./temporal-ray');
 function project(path){
  const fit=fitClosingRays(path);
  if(!fit)return;
  const [x,y,z,dx,dy,dz]=fit.x;
  const eta=(10-y)/dy,at=x+dx*eta-5,height=z+dz*eta-4.905*eta**2;
  // 88 cm centre height plus a ball radius. Only use the central part,
  // where the variation of tape height is small.
  if(!(-side*dy>6&&-side*dy<36&&dz<-.7&&eta>0&&eta<.08&&
       height>.12&&height<.9125&&Math.abs(at)<1.5))return;
  return {at,height,eta,time:fit.t+eta,speed:-side*dy,chi:fit.chi};
 }
 const a=project(arc),b=a&&project(arc.slice(0,-1));
 if(!b||a.eta>.055||Math.abs(a.time-b.time)>.015||
    Math.abs(a.height-b.height)>.07||Math.abs(a.at-b.at)>.15)return null;
 const n=x=>Math.round(x*1000)/1000;
 return {reason:'projected_tape_approach',t:last.t,winnerSide:-side,confidence:'low',
  alternative:'unobserved_tape_crossing_or_return',evidence:{
    rayIds:arc.flatMap(p=>p.ids),eta:n(a.eta),closingSpeed:n(a.speed),netX:n(a.at),
    projectedHeight:n(a.height),priorHeight:n(b.height),fitError:n(a.chi),contactObserved:false}};
}
module.exports={netApproach,shortStereoNet,projectedTape};
