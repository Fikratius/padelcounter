'use strict';
const {createRecoveryLane}=require('../integration/recovery-lane');
const {createContinuousMHT}=require('./neural-physical-mht');
const {createMonoFlightSupport}=require('./mono-flight-support');
const {auditMonoDepth,validateMonoDepth,auditContinuity}=require('./mono-depth-audit');
// Experimental, **estimated** single-game scorer. Input consists exclusively
// of calibrated device observations. Wall/floor order and the identity across
// occlusions cannot be certified by this estimator.
const {camerasForMount}=require('./observability');
const {valid}=require('./ray-flight');
const {createTerminalBounceCues}=require('./terminal-bounce-cues');
const {fitMonoNetDrop}=require('./mono-net-drop');
const {triangulate}=require('./tracker');
const {netApproach}=require('./net-approach');
const {serveWindows}=require('./serve-windows');
const {flightEndings}=require('./flight-endings');
const {receiverChase,restartedExchange,stalledAt}=require('./rally-continuity');
const {shortPlayEndings}=require('./short-play');
const {returnEndings}=require('./return-endings');
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
const median=a=>a.length?a.slice().sort((x,y)=>x-y)[Math.floor(a.length/2)]:NaN;
const n=x=>Math.round(x*1000)/1000;
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const span=a=>a.at(-1).t-a[0].t;
const during=(a,start,end)=>a.filter(q=>q.t>=start&&q.t<=end);
const proof=a=>a.flatMap(q=>q.ids);
function createObserver({mountSide,start,end},{rolling=false,mountGap=.015,mountDepth=.06}={}){
 if(![-1,1].includes(mountSide)||!(end>start))throw Error('invalid rig');
 const rig=new Map(camerasForMount(mountSide,mountGap,mountDepth).map(c=>[c.id,c]));
 const ball=[],poses=[],recoveryFrames=[],seen=new Set();
 let last=-Infinity,ready=-Infinity,ambiguous=0,nextTrim=-Infinity;
 const depthAudit={mono:0,stereo:0,triangulationFailed:0,wrongSide:0,validDepth:0,depthBands:[0,0,0,0],poseFeetHistogram:{},sigmaBands:[0,0,0,0,0]};
 return frames=>{
 if(!Array.isArray(frames)||!frames.length)throw Error('invalid rig');
 for(const {t,readyAt,candidates,players:p} of frames){
  if(!(t>last&&t>=start&&t<end&&readyAt>=t&&readyAt>=ready&&Number.isFinite(readyAt)))throw Error('invalid clock');
  last=t;ready=readyAt;
  if(rolling&&t>=nextTrim){
   nextTrim=t+4;
   // Retain the 14 s retry window plus preparation and formation history.
   while(ball.length&&ball[0].t<t-18)for(const id of ball.shift().ids)seen.delete(id);
   while(poses.length&&poses[0].t<t-18)poses.shift();
  }
  if(readyAt-t>.50001)continue;
  if(p&&p.t>(poses.at(-1)?.t??-Infinity)&&p.t<=t&&p.readyAt>=p.t&&p.readyAt<=readyAt){
   const feet=p.players.filter(q=>q.observed&&q.xy?.length===2&&q.xy.every(Number.isFinite)&&
    q.xy[0]>=0&&q.xy[0]<=10&&q.xy[1]>=0&&q.xy[1]<=20&&q.side===Math.sign(q.xy[1]-10))
    .map(q=>({x:q.xy[0]-5,d:Math.abs(q.xy[1]-10),side:q.side}));
   poses.push({t:p.t,feet});
   depthAudit.poseFeetHistogram[feet.length]=(depthAudit.poseFeetHistogram[feet.length]??0)+1;
  }

  const rs=candidates.filter(r=>{
   const c=rig.get(r?.camera);
   if(!c||!valid(r)||r.predicted||r.side!==c.side||r.provenance!=='input_ray'||
      typeof r.observationId!=='string'||!r.observationId||seen.has(r.observationId)||
      !(r.readyAt>=t&&r.readyAt<=readyAt)||r.origin.some((x,i)=>Math.abs(x-c.o[i])>1e-6))return false;
   const f=dot(r.direction,c.f);
   return f>0&&Math.abs(dot(r.direction,c.r))<=f*Math.tan(55*Math.PI/180)&&Math.abs(r.direction[2])<=f;
  });
  if(!rolling)recoveryFrames.push({t,readyAt,candidates:rs});
  if(!rs.length)continue;
  if(rs.length>2||rs.length===2&&(rs[0].side!==rs[1].side||rs[0].camera===rs[1].camera||
    rs[0].observationId===rs[1].observationId)){ambiguous++;continue;}
  const ids=rs.map(r=>r.observationId);
  ids.forEach(id=>seen.add(id));
  // Distant pairs have poor depth precision. Use them only for coarse
  // location and use elevation directly for the sign of a rebound.
  const st=rs.length===2&&triangulate(rs,{minAngle:.005,maxSigma:2,allowOutside:true});
  const side=rs[0].side;
  const pos=st&&Math.sign(st.position[0])===side?st.position:null;
  if(rs.length===1)depthAudit.mono++;else {depthAudit.stereo++;if(!st)depthAudit.triangulationFailed++;else if(!pos)depthAudit.wrongSide++;}
  if(pos){depthAudit.sigmaBands[st.sigma<=.15?0:st.sigma<=.35?1:st.sigma<=.75?2:st.sigma<=1.5?3:4]++;depthAudit.validDepth++;const d=Math.abs(pos[0]);depthAudit.depthBands[d<=4.5?0:d<=7?1:d<11?2:3]++;}
  ball.push({t,readyAt,side,ids,rayEvidence:rs,h:mean(rs.map(r=>Math.atan2(r.direction[1],Math.abs(r.direction[0])))),
   v:mean(rs.map(r=>Math.asin(r.direction[2]))),d:pos?Math.abs(pos[0]):null,z:pos?.[2]??null});
 }
 return {ball,poses,ambiguous,depthAudit,recoveryFrames,mountSide,end:last+.000001};
 };
}
function observe(device){
 return createObserver(device)(device.frames);
}
function serviceWindows(ball,poses,trace=null){
 const starts=[];
 for(let i=0;i<ball.length;i++){
  const t=ball[i].t;
  if(i&&t-ball[i-1].t<4)continue;
  const before=during(poses,t-2.1,t-.3);
  const plausible=[];
  const check=trace&&{t,poseFrames:before.length,attempts:[]};
  for(const side of [-1,1]){
   const formation=[];
   for(const {feet} of before){
    const own=feet.filter(q=>q.side===side),other=feet.filter(q=>q.side===-side);
    const server=own.filter(q=>q.d>=6.8);
    if(server.length===1&&own.some(q=>q.d<5.8)&&other.length===2&&other.every(q=>q.d>5.7))
     formation.push(server[0].x);
   }
   const x=median(formation);
   const detail=check&&{side,formationFrames:formation.length,stage:'formation'};
   if(check)check.attempts.push(detail);
   if(formation.length<3||formation.length<before.length*.45||Math.abs(x)<.35||
    median(formation.map(a=>Math.abs(a-x)))>.45)continue;
   const arrivals=during(ball,t,t+.73).filter(q=>q.side===-side);
   if(detail)Object.assign(detail,{stage:'receiver',arrivalFrames:arrivals.length});
   if(arrivals.length<5||span(arrivals)<.12)continue;
   const head=arrivals.slice(0,3),tail=arrivals.slice(-4);
   const change=mean(head.map(q=>q.v))-mean(tail.map(q=>q.v));
   const range=arrivals.filter(q=>q.d!=null);
   if(detail)detail.stage='trajectory';
   if(change<.065&&!(range.length>=4&&range.at(-1).d-range[0].d>2))continue;
   if(detail)detail.stage='diagonal';
   if(median(tail.map(q=>q.h))*x>=0)continue;
   if(detail)detail.stage='accepted';
   plausible.push({start:t,side,serverX:n(x),formationFrames:formation.length,rayIds:proof(arrivals)});
  }
  if(plausible.length===1)starts.push(plausible[0]);
  if(check)trace.push({...check,accepted:plausible.length===1});
 }
 return starts;
}
function netDrop(a,i){
 const p=a[i];
 if(!p.d||p.d>1.8||p.z>1.1)return null;
 const before=during(a,p.t-.32,p.t).filter(q=>q.d&&q.side===p.side);
 const after=during(a,p.t+.01,p.t+.34);
 if(before.length<4||span(before)<.095||before[0].d-p.d<1.6||after.length<2||
  after.some(q=>q.side!==p.side)||after.at(-1).v>-.3||after.at(-1).v-p.v>-.32)return null;
 const near=after.filter(q=>Math.abs(q.h)>1&&q.v<-.12);
 if(near.length<3||span(near)<.055||near.at(-1).v-near[0].v>-.1){
  // With the housing on the other side the ball may reappear only
  // briefly. Extrapolate the last 3 stereo heights to the net and
  // require a new, steeply descending bearing on the hitter's side.
  const first=before.at(-3),dt=p.t-first.t;
  const speed=(first.d-p.d)/dt;
  const eta=p.d/speed;
  const z=p.z+((p.z-first.z)/dt-4.905*dt)*eta-4.905*eta*eta;
  const tail=near.at(-1);
  if(!(speed>5&&speed<35&&eta>0&&eta<.12&&z>.1&&z<.84&&tail&&
       tail.t>p.t+eta&&tail.v<-.4&&tail.h*p.h>0&&after[0].v<p.v&&
       after.every(q=>q.d==null||q.d<p.d+.15)))return null;
  return {reason:'low_approach_and_reappearance',winnerSide:-p.side,t:tail.t,confidence:'low',
   alternative:'unobserved_crossing',evidence:{rayIds:proof([...before,...after]),projectedHeight:n(z),eta:n(eta)}};
 }
 return {reason:'net_approach_and_drop',winnerSide:-p.side,t:near.at(-1).t,confidence:'medium',
  alternative:'unobserved_crossing',evidence:{rayIds:proof([...before,...after]),lastDepth:n(p.d),fall:n(near[0].v-near.at(-1).v)}};
}
function deepTurn(a,i){
 const p=a[i];
 if(p.v>-.045||p.d<7.7)return null;
 const near=during(a,p.t-.35,p.t+.29).filter(q=>q.side===p.side&&q.d>6);
 const left=near.filter(q=>q.t<p.t),right=near.filter(q=>q.t>p.t);
 if(left.length<5||right.length<4||near.some(q=>q.v<p.v)||left[0].v<.14||right.at(-1).v<.015)return null;
 const center=median(near.filter(q=>Math.abs(q.t-p.t)<.09).map(q=>q.d));
 const opening=median(left.slice(0,3).map(q=>q.d)),ending=median(right.slice(-3).map(q=>q.d));
 if(center<8.65||opening>center-.5||ending>center-.2)return null;
 // Reversal of lateral bearing during a deep descent is compatible
 // with a glass rebound. A floor-first history remains plausible.
 if((p.h-left[0].h)*(right.at(-1).h-p.h)>=0)return null;
 return {reason:'deep_seam_reversal',winnerSide:p.side,t:p.t,confidence:'low',alternative:'floor_first',
  evidence:{rayIds:proof(near),depths:[opening,center,ending].map(n)}};
}
function lateralTurn(a,i){
 const p=a[i];
 if(Math.abs(p.h)<.55||p.v<.1)return null;
 const near=during(a,p.t-.28,p.t+.22).filter(q=>q.side===p.side);
 const left=near.filter(q=>q.t<p.t),right=near.filter(q=>q.t>p.t);
 if(left.length<4||right.length<4||span(left)<.09||span(right)<.08||
  near.some((q,j)=>j&&(q.t-near[j-1].t>.085||q.v>near[j-1].v+.025)))return null;
 const before=Math.abs(p.h)-Math.abs(left[0].h),after=Math.abs(p.h)-Math.abs(right.at(-1).h);
 // A ball moving deeper can turn off the wall while the azimuth keeps
 // moving towards centre. Look for an abrupt increase in inward speed.
 const rise=p.t-left[0].t,fall=right.at(-1).t-p.t;
 const inward=before/rise+after/fall;
 if(inward<.4||after<.10||left[0].v-p.v<.14||p.v-right.at(-1).v<.07||
    near.some(q=>q.h*p.h<0)||Math.abs(before/rise)>.65)return null;
 const z=.76+5*Math.tan(p.v)/Math.abs(Math.sin(p.h));
 if(z<1||z>4)return null;
 return {reason:'high_lateral_reversal',winnerSide:p.side,t:p.t,confidence:'medium',
  alternative:'racket_or_projection',evidence:{rayIds:proof(near),heightIfWall:n(z),inwardRateChange:n(inward)}};
}
function attackReset(a,i,poses){
 const p=a[i];
 if(!p.d||p.z>.15||p.d<1||p.d>6.8)return null;
 const near=during(a,p.t-.22,p.t+.59).filter(q=>q.d&&q.side===p.side);
 const before=near.filter(q=>q.t<p.t),after=near.filter(q=>q.t>p.t);
 if(before.length<3||after.length<8||before[0].z-p.z<.48||after.at(-1).d-p.d<1.4||
   after.at(-1).z-p.z<.45||near.some(q=>q.z<p.z))return null;
 const back=during(a,p.t+.63,p.t+1.35).filter(q=>q.side===-p.side&&q.d!=null);
 if(back.length<3||back.at(-1).d-back[0].d<1)return null;
 // Require an observable change in the players' formation in addition
 // to an incoming bounce and a short return. A reset is never proof.
 const depth=t=>median(during(poses,t,t+.8).map(q=>q.feet.filter(f=>f.side===p.side))
  .filter(q=>q.length===2).map(q=>mean(q.map(f=>f.d))));
 const advance=depth(p.t-.7)-depth(p.t+2);
 if(!(advance>.45))return null;
 return {reason:'attack_then_apparent_reset',winnerSide:-p.side,t:p.t,confidence:'low',
  alternative:'live_return',evidence:{rayIds:proof([...near,...back]),advance:n(advance)}};
}
const {createNetBridgeAudit}=require('./net-blind-zone-bridge');
const {createMixedBounceCues}=require('./mixed-bounce-fit');
function auditPhysicalEndings(play,mountSide){
 const rows=play.filter(p=>p.rayEvidence?.length&&Number.isFinite(p.readyAt));
 const bounce=createTerminalBounceCues();
 const bridge=[-1,1].includes(mountSide)?createNetBridgeAudit({mountSide}):null;
 let last=-Infinity;for(const p of rows)if(p.t>last){bridge?.push({t:p.t,readyAt:p.readyAt,candidates:p.rayEvidence});last=p.t;}
 for(const p of rows)bounce.push({t:p.t,readyAt:p.readyAt,candidates:p.rayEvidence});
 const wide=process.env.SWOOSH_MIXED_WIDE_SHADOW==='1'?createMixedBounceCues({window:.4,maxGap:.085,allowStereoOnly:process.env.SWOOSH_STEREO_BEARING_SHADOW==='1'}):null;
 if(wide)for(const p of rows)wide.push({t:p.t,readyAt:p.readyAt,candidates:p.rayEvidence});
 const mixed=process.env.SWOOSH_MIXED_BOUNCE_SHADOW==='1'?createMixedBounceCues():null;
 if(mixed)for(const p of rows)mixed.push({t:p.t,readyAt:p.readyAt,candidates:p.rayEvidence});
 return {wideMixedBounce:wide?.report()??null,mixedBounce:mixed?.report()??null,bridge:bridge?.report()??null,bounce:bounce.report(),net:fitMonoNetDrop(rows.map(p=>({t:p.t,readyAt:p.readyAt,rs:p.rayEvidence}))),scoreEligible:false};
}
function analyzeRigGame(device,{allowMonoNet=false,departures=false}={}){
 return analyzeObservations({...observe(device),end:device.end},{allowMonoNet,departures});
}
// These trackers only feed the report. The prefix scorer consumes no
// audit output, so a full replay needs one pass over the released rays.
function auditRigObservations({ball,poses,ambiguous,depthAudit,recoveryFrames,mountSide}){
 const recovery=createRecoveryLane({mountSide});
 for(const q of recoveryFrames??ball.map(q=>({t:q.t,readyAt:q.readyAt,candidates:q.rayEvidence??[]})))if(Number.isFinite(q.readyAt)&&q.readyAt>=q.t)recovery.push(q,{});
 const mhtAudit={frames:0,selected:0,monoSelected:0,competingFrames:0,competingSelected:0,scoreEligible:false};
 if(process.env.SWOOSH_MHT_SHADOW==='1'&&recoveryFrames?.length&&[-1,1].includes(mountSide)){
  const tracker=createContinuousMHT({mountSide,mountGap:.015,mountDepth:.06,lag:.5,retainStereoSeeds:true,courtTopology:true,rapidSurfaceTransitions:true});
  for(const f of recoveryFrames){const q=tracker.push([f]).rows[0];mhtAudit.frames++;mhtAudit.selected+=+!!q?.selected;mhtAudit.monoSelected+=+(q?.selected?.observationIds?.length===1);if(f.candidates.length>2){mhtAudit.competingFrames++;mhtAudit.competingSelected+=+!!q?.selected;}}
 }
 const monoFlight=createMonoFlightSupport();
 for(const q of ball)if(Number.isFinite(q.readyAt)&&q.readyAt>=q.t)monoFlight.push({t:q.t,readyAt:q.readyAt,candidates:q.rayEvidence??[]});
 return {observed:ball.length,poses:poses.length,ambiguous,depthAudit,monoDepthAudit:auditMonoDepth(ball),monoDepthValidation:validateMonoDepth(ball),trajectoryContinuity:auditContinuity(ball),monoFlightSupport:monoFlight.report(),recoveryLaneAudit:{...recovery.report(),scoreEligible:false},mhtAudit};
}
function analyzeObservations(observed,{allowMonoNet,departures,collectDiagnostics=true},closedThrough=-Infinity,cursor=null){
 const {ball,poses,mountSide,end}=observed;
 const serveDiagnostics={};
 const starts=departures?serveWindows(ball,poses,null,cursor,serveDiagnostics):serviceWindows(ball,poses);
 const rallies=[];
 for(const [i,window] of starts.entries()){
  if(window.start<=closedThrough)continue;
  const restart=departures&&restartedExchange(rallies.at(-1),window,ball,poses);
  if(restart)rallies.pop();
  const serve=restart?{...window,restart}:window;
  const limit=starts[i+1]?.start??end;
  const play=ball.filter(q=>q.t>=serve.start&&q.t<limit);
  const endings=departures?flightEndings(play,serve,limit):[];
  if(departures){
   const context=poses.filter(p=>p.t<limit);
   const chase=receiverChase(play,serve,limit,context);
   const extra=[...shortPlayEndings(play,serve,limit,context),
                ...returnEndings(play,serve,limit,context)];
   if(chase)extra.push(chase);
   for(const e of extra)if(!endings.some(q=>q.winnerSide===e.winnerSide&&Math.abs(q.t-e.t)<.5))
    endings.push(e);
  }
  for(let j=0;j<play.length;j++){
   if(play[j].t-serve.start<1.1)continue;
   const e=netDrop(play,j)??lateralTurn(play,j)??deepTurn(play,j)??attackReset(play,j,poses)??
    (allowMonoNet?netApproach(play,j):null);
   if(!e||endings.some(q=>Math.abs(q.t-e.t)<.5&&
     (q.reason===e.reason||departures&&q.winnerSide===e.winnerSide)))continue;
   const reset=e.reason==='attack_then_apparent_reset';
   // A distant seam reversal is as ambiguous as a single deep bounce.
   // Allow the same time for a slow continuation to become visible.
   const window=reset?3.7:departures&&e.reason==='deep_seam_reversal'?5:3;
   const follow=during(play,e.t+(reset?1.45:.66),e.t+window);
   if(follow.length>=3||e.t+window>limit)continue;
   endings.push(e);
  }
  const decision=endings.length===1?endings[0]:{reason:endings.length?'competing_outcomes':'unknown_ending',winnerSide:null,t:null,endings};
  const lastObservedAt=departures&&decision.t==null?stalledAt(play,limit):undefined;
  rallies.push({start:serve.start,serve,observed:play.length,...decision,readyAt:end,
   ...(process.env.SWOOSH_TERMINAL_SHADOW==='1'?{physicalEndingAudit:auditPhysicalEndings(play,mountSide)}:{}),
   ...(lastObservedAt!=null?{lastObservedAt}:{})});
 }
 const diagnostics=collectDiagnostics?
  {...auditRigObservations(observed),serveWindows:starts.length,serveDiagnostics}:null;
 return {rallies,diagnostics};
}
module.exports={auditPhysicalEndings,observe,serviceWindows,analyzeRigGame,createObserver,analyzeObservations};
