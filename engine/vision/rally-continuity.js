'use strict';
// Circumstantial evidence for the estimated lane only. Neither player
// positions nor a change of service box can prove the winner of a point.
const {runs}=require('./flight-endings');
const n=x=>Math.round(x*1000)/1000;
const pair=(q,s)=>q.feet.filter(f=>f.side===s);
const span=g=>g.at(-1).t-g[0].t;
const flank=s=>Math.sign(s.projectedX??s.serverX);
const motion=g=>Math.hypot(g.at(-1).h-g[0].h,g.at(-1).v-g[0].v);
const active=g=>g.length>=4&&span(g)>=.055&&(motion(g)>.05||g.filter(p=>p.d>0).length>=3);

// A diagonal serve can end with no resolved return. Require the receiver
// to move towards the corner, then recover while still pinned deep. Both
// opponents must advance or hold the front and there must be no live arc.
// The partial second-serve case requires the measured preparation as well.
function receiverChase(play,serve,limit,poses){
  const t=serve.start,side=serve.side,sign=-flank(serve);
  if(!sign||limit<t+5)return;
  const launch=play.filter(p=>p.t<=t+1.35);
  const reach=launch.filter(p=>p.side===-side);
  const partial=serve.method==='partial_retry'&&serve.attempts?.length===2&&
    serve.preparationRayIds?.length>=6&&launch.filter(p=>p.side===side&&p.d>0&&p.h*sign>0).length>=5;
  if(!partial&&!(reach.length>=6&&span(reach)>.15&&reach.every(p=>p.h*sign>0)&&
      reach[0].v-reach.at(-1).v>.14&&reach.at(-1).v<-.045))return;
  if(runs(play.filter(p=>p.t>t+1.35&&p.t<=t+5)).some(active))return;
  const positions=[];
  for(const q of poses){
    if(q.t<t-.65||q.t>t+4.4)continue;
    const receivers=pair(q,-side),attack=pair(q,side);
    if(receivers.length!==2||receivers.some(f=>f.d<6))continue;
    const wide=receivers.reduce((a,b)=>a.x*sign>b.x*sign?a:b);
    positions.push({t:q.t,x:wide.x*sign,d:wide.d,
      front:attack.length===2&&attack.every(f=>f.d<4.8)});
  }
  const prep=positions.filter(p=>p.t<t+.2);
  if(prep.length<2)return;
  const x=prep.reduce((a,q)=>a+q.x,0)/prep.length;
  const chase=positions.filter(p=>p.t>t+.65&&p.t<t+2.6&&p.x>3.5&&p.x>x+.45);
  if(chase.length<3||span(chase)<.35)return;
  const corner=chase.reduce((a,b)=>a.d>b.d?a:b);
  const retreat=positions.filter(p=>p.t>corner.t&&p.x<corner.x-.35&&p.front);
  if(corner.d<8||retreat.length<3||span(retreat)<.35)return;
  return {reason:partial?'partial_retry_then_corner_chase':'serve_then_corner_chase',
    t:corner.t,winnerSide:side,confidence:'low',alternative:'unobserved_return_or_service_fault',
    evidence:{rayIds:[...(serve.preparationRayIds??[]),...launch.flatMap(p=>p.ids)],
      poseTimes:[...prep,...chase,...retreat].map(p=>p.t),receiverShift:n(corner.x-x),
      receiverDepth:n(corner.d),arrivalFrames:reach.length,returnObserved:false}};
}

// A long interruption, with players approaching the net and then setting
// up to serve again from the same box. Only combine an unresolved exchange.
// Keep the original serve and its evidence for inspection and gap repair.
function restartedExchange(prior,next,ball,poses){
  if(!prior||prior.reason!=='unknown_ending'||prior.serve.restart||
     next.side!==prior.serve.side||!flank(next)||flank(next)!==flank(prior.serve))return;
  const start=prior.serve.start,end=next.attempts[0].start;
  if(end-start<=14)return;
  const groups=runs(ball.filter(p=>p.t>start+1.35&&p.t<end-.8)).filter(active);
  for(let i=1;i<groups.length;i++){
    const a=groups[i-1].at(-1).t,b=groups[i][0].t;
    if(b-a<5||![-1,1].every(s=>groups.slice(0,i).some(g=>g[0].side===s)))continue;
    // A stoppage at the net differs from an ordinary rally ending with
    // both receivers holding behind the service line.
    const regroup=poses.filter(p=>p.t>a&&p.t<Math.min(end-2,b+2)&&
      [-1,1].every(s=>p.feet.some(f=>f.side===s&&f.d<4))&&p.feet.some(f=>f.d<2.5));
    if(regroup.length<3||span(regroup)<.35)continue;
    return {reason:'same_box_after_interruption',previous:prior.serve,
      quiet:[a,b],poseTimes:regroup.map(p=>p.t),alternative:'missed_intervening_point'};
  }
}

// Isolated reflections should not keep a stalled rally alive indefinitely.
function stalledAt(play,limit){
  if(!play.length||limit-play[0].t<5)return;
  const last=runs(play).findLast(active)?.at(-1)??play.at(-1);
  if(limit-last.t>=5)return last.t;
}

module.exports={receiverChase,restartedExchange,stalledAt};
