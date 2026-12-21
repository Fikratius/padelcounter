'use strict';
// A conservative search through the *output* of the under-tape optics.
// No terminal labels, source reconstructions or team assignment are inputs.
// The serve line is beyond the usual 4 px stereo range. Infer the departure
// direction closer to the net and compare with preceding foot observations.
const {camerasForMount}=require('../../engine/vision/observability');
const {triangulate}=require('../../engine/vision/tracker');
const {valid}=require('../../engine/vision/ray-flight');
const {fitNetEnding}=require('../../engine/vision/net-ending-fit');
const {createTerminalBounceCues}=require('../../engine/vision/terminal-bounce-cues');
const finite=Number.isFinite, eps=1e-8, norm=v=>Math.hypot(...v);
const sub=(a,b)=>a.map((v,i)=>v-b[i]), dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const advisory={confirmed:false,scoreEligible:false,identityCertified:false};
const point=(arc,dt)=>arc.p.map((p,i)=>p+arc.v[i]*dt-(i===2?4.905*dt*dt:0));
const copy=x=>JSON.parse(JSON.stringify(x));

function allowed(r,rig,t,readyAt){
 const c=rig.get(r?.camera);
 if(!c||!valid(r)||r.side!==c.side||norm(sub(r.origin,c.o))>1e-6||r.predicted||
    r.provenance!=='input_ray'||typeof r.observationId!=='string'||!r.observationId||
    !finite(r.readyAt)||r.readyAt<t-eps||r.readyAt>readyAt+eps)return false;
 const d=dot(r.direction,c.f);
 return d>.001&&Math.abs(dot(r.direction,c.r))<=d*Math.tan(55*Math.PI/180)&&Math.abs(r.direction[2])<=d;
}

// Short weighted ballistic regression on independently triangulated points.
// The slightly looser depth gate is for direction proposals only. No relaxed
// triangulations enter the existing terminal fits or the confirmed board.
function flight(rows){
 if(rows.length<4||rows.at(-1).t-rows[0].t<.059)return null;
 const t=rows[0].t,side=rows[0].side;
 const dt=rows.map(q=>q.t-t),weight=rows.map(q=>1/(.045+q.sigma)**2);
 const total=weight.reduce((s,w)=>s+w,0),mean=a=>a.reduce((s,w,i)=>s+w*weight[i],0)/total;
 const m=mean(dt),varT=mean(dt.map(d=>(d-m)**2));
 const values=[0,1,2].map(j=>rows.map((r,i)=>r.xyz[j]+(j===2?4.905*dt[i]**2:0)));
 const v=values.map(a=>mean(a.map((x,i)=>x*(dt[i]-m)))/varT);
 const p=values.map((a,j)=>mean(a)-v[j]*m);
 const a={p,v,t,side,last:rows.at(-1).t};
 const residual=Math.max(...rows.map((r,i)=>norm(sub(r.xyz,point(a,dt[i])))));
 if(residual>.32||norm(v)>38||Math.abs(v[1])<4||Math.abs(v[1])*dt.at(-1)<.45)return null;
 return {...a,residual,observations:rows.flatMap(r=>r.ids)};
}

function launch(a,contexts){
 if(a.side*a.v[1]>-4)return null;
 const toNet=(10-a.p[1])/a.v[1],net=point(a,toNet);
 if(toNet<=0||toNet>1.3||net[2]<.75||net[2]>3.5||net[0]<0||net[0]>10)return null;
 for(let i=contexts.length-1;i>=0;i--){
  const ctx=contexts[i];
  if(ctx.t>a.t||a.t-ctx.t>.85)continue;
  const possible=[];
  for(const p of ctx.players){
   if(p.side!==a.side||Math.abs(p.xy[1]-10)<6.8)continue;
   // Approximate contact slightly in front of the player. Keep the
   // extrapolation short, bounded and explicit in the report.
   const dt=(p.xy[1]-.55*a.side-a.p[1])/a.v[1];
   if(dt<-.42||dt>.06||ctx.t>a.t+dt+.12||ctx.t<a.t+dt-.45)continue;
   const hit=point(a,dt);
   if(hit[2]<.08||hit[2]>1.45||Math.abs(hit[0]-p.xy[0])>1.45)continue;
   const receiver=contexts.some(z=>z.t<=a.t&&Math.abs(z.t-ctx.t)<.4&&z.players.some(q=>
     q.side===-p.side&&Math.abs(q.xy[1]-10)>4&&(q.xy[0]-5)*(p.xy[0]-5)<0));
   if(!receiver)continue;
   possible.push({t:a.t+dt,foot:p.xy,side:a.side,netTime:a.t+toNet,projectedNet:net,
    predictedContact:hit,footTime:ctx.t,firstRay:a.t,rayIds:a.observations,residual:a.residual});
  }
  if(possible.length===1)return possible[0];
  if(possible.length>1)return null;
 }
 return null;
}
// A near-stationary cluster of low bearings can be compatible with a
// service preparation. Intersect each viewing ray with the *hypothetical*
// service depth of an observed player. This is a feasibility test only.
// If there is a measured stereo range it must also support that depth.
function prep(rows,contexts){
 const q=rows.at(-1),s=q.rs[0].side;
 const band=rows.filter(r=>q.t-r.t<=.2&&r.rs[0].side===s);
 if(band.length<3||q.t-band[0].t<.039)return null;
 const matches=[];
 for(const p of contexts){
  if(q.t-p.t>.35||p.t>q.t)continue;
  const players=p.players.filter(a=>a.side===s&&Math.abs(a.xy[1]-10)>=6.8);
  // A partner can be briefly occluded. Require nearby evidence for a
  // separate player, never a hard-coded team or source track identity.
  const partner=contexts.some(z=>Math.abs(p.t-z.t)<=.25&&z.players.some(a=>a.side===s&&
   Math.abs(a.xy[1]-10)<=6&&players.every(q=>norm(sub(q.xy,a.xy))>2)));
  const opposite=p.players.some(a=>a.side===-s&&Math.abs(a.xy[1]-10)>4);
  if(!opposite||!partner)continue;
  const eligible=players.filter(({xy})=>{
   const support=band.filter(r=>{
    if(r.st&&Math.abs(Math.abs(r.st.position[0])-Math.abs(xy[1]-10))>1.8)return false;
    return r.rs.every(({origin:o,direction:d})=>{
     if(Math.abs(d[0])<.7)return false;
     const k=(xy[1]-10-.55*s-o[0])/d[0];
     const x=5+o[1]+d[1]*k,z=o[2]+d[2]*k;
     return k>0&&z>=.02&&z<=1.35&&Math.abs(x-xy[0])<1.35;
    });
   });
   return support.length>=3&&support.at(-1)===q&&q.t-support[0].t>=.039;
  });
  if(eligible.length===1)matches.push({xy:eligible[0].xy,t:p.t});
 }
 const a=matches.at(-1);
 if(!a||matches.length<2||Math.abs(a.xy[0]-5)<.2)return null;
 if(!matches.slice(0,-1).some(b=>a.t-b.t>.065&&norm(sub(a.xy,b.xy))<1))return null;
 return {side:s,t:q.t,foot:a.xy,footTime:a.t,firstRay:band[0].t,
   rayIds:band.flatMap(r=>r.rs.map(x=>x.observationId)),projectedNet:null};
}

// The viewing pairs have no common optical centre. An interruption
// during transfer does not prove a crossing. Require sustained observations
// from the diagonally opposite service box and keep identity unresolved.
function diagonal(prep,rows){
 const q=rows.at(-1),s=prep.side;
 if(q.t-prep.t<.32||q.t-prep.t>1.65||q.rs[0].side!==-s)return null;
 const tail=rows.filter(r=>q.t-r.t<=.16&&r.rs.every(x=>x.side===-s&&
   (prep.foot[0]-5)*x.direction[1]<0&&Math.abs(x.direction[2])<.35));
 if(tail.length<3||q.t-tail[0].t<.039||tail.at(-1)!==q)return null;
 return {oppositeRayIds:tail.flatMap(r=>r.rs.map(x=>x.observationId)),oppositeFirstRay:tail[0].t};
}

function createRigRallies({mountSide=1,mountGap=.015,mountDepth=.06,lag=.5}={}){
 if(![-1,1].includes(mountSide)||!(lag>=.2&&lag<=.5))throw Error('invalid one-sided rig');
 const rig=new Map(camerasForMount(mountSide,mountGap,mountDepth).map(c=>[c.id,c]));
 const counts={frames:0,invalidRays:0,ambiguousFrames:0,monoFrames:0,pairedFrames:0,
   triangulations:0,flightFits:0,departureCandidates:0,serveAttempts:0,netFits:0,doubleBounces:0};
 let last=-Infinity,watermark=-Infinity,peopleT=-Infinity,stereo=[],observations=[],contexts=[];
 let cone=null,lastScan=-Infinity,lastMotion=-Infinity,pending=null,active=null;
 const serves=[],reviews=[],departures=[],bounce=createTerminalBounceCues();
 function close(f,reason){
  const review={attemptId:active.id,reason,readyAt:f.readyAt,lastMotion,
   gaps:active.gaps,winnerSide:null,...advisory};
  reviews.push(review);active=null;
  return review;
 }
 function push(f){
  const {t,readyAt,candidates,players}=f;
  if(!finite(t)||t<0||t<=last||!finite(readyAt)||readyAt<t||readyAt<watermark||!Array.isArray(candidates))
   throw Error('invalid rig replay clock');
  last=t;watermark=readyAt;counts.frames++;
  const result=[];
  const onTime=readyAt-t<=lag+eps;
  if(onTime&&players&&finite(players.t)&&players.t>peopleT&&players.t<=t&&
     finite(players.readyAt)&&players.readyAt>=players.t&&players.readyAt<=readyAt&&Array.isArray(players.players)){
   peopleT=players.t;
   const visible=players.players.filter(q=>q.observed===true&&Array.isArray(q.xy)&&q.xy.length===2&&
    q.xy.every(finite)&&q.xy[0]>=0&&q.xy[0]<=10&&q.xy[1]>=0&&q.xy[1]<=20&&
    [-1,1].includes(q.side)&&q.side===Math.sign(q.xy[1]-10));
   contexts.push({t:peopleT,players:visible.map(p=>({xy:p.xy.slice(),side:p.side}))});
  }
  contexts=contexts.filter(p=>t-p.t<=1.4);
  const rs=candidates.filter(r=>onTime&&allowed(r,rig,t,readyAt));
  counts.invalidRays+=candidates.length-rs.length;
  const ambiguous=rs.length>2||rs.length===2&&
   (rs[0].side!==rs[1].side||rs[0].camera===rs[1].camera||rs[0].observationId===rs[1].observationId);
  if(ambiguous){counts.ambiguousFrames++;stereo=[];pending=null;cone=null;observations=[];}
  const clean=ambiguous?[]:rs;
  const frame={t,readyAt,candidates:clean};
  const b=bounce.push(frame);
  const double=b?.kind==='double_bounce_candidate'?b:null;
  if(double)counts.doubleBounces++;
  observations=observations.filter(q=>t-q.t<=.85);
  const side=clean[0]?.side;
  if(clean.length){
   const prev=observations.at(-1);
   if(prev&&t-prev.t<=.065&&prev.rs.some(a=>clean.some(c=>{
    if(a.camera!==c.camera)return false;
    const rate=norm(sub(a.direction,c.direction))/(t-prev.t);
    return rate>.5&&rate<12;
   })))lastMotion=t;
   observations.push({t,readyAt,rs:clean});
  }
  counts.monoFrames+=+(clean.length===1);counts.pairedFrames+=+(clean.length===2);
  const st=clean.length===2&&triangulate(clean,{minAngle:.012,maxSigma:.6,maxGap:.05});
  if(st&&Math.sign(st.position[0])===side)observations.at(-1).st=st;
  if(clean.length&&(!active||t-active.t>4)){
   const next=prep(observations,contexts);
   if(next&&(!cone||cone.side===next.side||t-cone.t>1.65))cone=next;
   const match=cone&&diagonal(cone,observations);
   if(match){
    const paired=pending&&pending.side===cone.side&&Math.abs(pending.t-cone.t)<.4;
    if(active)result.push(close(f,'next_departure_before_outcome'));
    active={gaps:[],...(paired?pending:cone),...match,id:'serve-'+(serves.length+1),kind:'possible_serve',readyAt,
     method:paired?'stereo_departure_diagonal_bearings':'foot_cone_diagonal_bearings',
     legal:null,attempt:null,...advisory};
    serves.push(active);counts.serveAttempts++;result.push(active);
    lastMotion=t;cone=null;pending=null;
   }
  }
  if(st&&Math.sign(st.position[0])===side){
   counts.triangulations++;
   const [y,x,z]=st.position,xyz=[x+5,y+10,z];
   if(stereo.length&&(stereo.at(-1).side!==side||t-stereo.at(-1).t>.065))stereo=[];
   stereo.push({t,xyz,side,sigma:st.sigma,ids:clean.map(r=>r.observationId)});
   stereo=stereo.filter(q=>t-q.t<=.2+eps);
   const arc=flight(stereo);
   if(arc){
    counts.flightFits++;lastMotion=t;
    if(pending&&pending.side!==side&&side*arc.v[1]>0&&Math.abs(arc.t-pending.netTime)<.6){
     const dt=(10-arc.p[1])/arc.v[1];
     const receive=point(arc,dt);
     if(dt<0&&dt>-.6&&Math.abs(arc.t+dt-pending.netTime)<.16&&
        norm(sub(receive,pending.projectedNet))<1.6){
      const cross=pending;pending=null;
      if(active)result.push(close(f,'next_departure_before_outcome'));
      active={gaps:[],...cross,id:'serve-'+(serves.length+1),kind:'possible_serve',readyAt,
       method:'paired_flights',oppositeRayIds:arc.observations,oppositeFirstRay:arc.t,legal:null,attempt:null,...advisory};
      serves.push(active);counts.serveAttempts++;result.push(active);
     }
    }
    if(!pending&&(!active||t-active.readyAt>3)){
     const q=launch(arc,contexts);
     if(q&&q.t-(departures.at(-1)?.t??-Infinity)>1){
      pending=q;departures.push({...q,readyAt,...advisory});counts.departureCandidates++;
     }
    }
   }
  }
  if(pending&&t-pending.netTime>1)pending=null;
  if(active&&double&&double.firstBounce.t>=active.t){
   active.evidence={kind:'double_bounce_candidate',t:double.t,readyAt,side:double.firstBounce.side};
  }
  if(active&&t-lastScan>.12&&observations.length>=10&&observations.at(-1).t===t&&
     observations.slice(-3).every(q=>q.rs.every(r=>r.direction[2]<0))){
   lastScan=t;
   const fits=fitNetEnding(observations).hypotheses;
   if(fits.length===1&&fits[0].t>=active.t){
    const q=fits[0];counts.netFits++;
    active.evidence={kind:'possible_net_drop',t:q.t,side:q.side,readyAt,observedFloor:false};
   }
  }
  // An observation break is a review marker, never a terminal proof.
  // Stop waiting for the result only when another serve is detected.
  if(active&&t-lastMotion>1.5&&active.gaps.at(-1)?.lastMotion!==lastMotion){
   const gap={lastMotion,readyAt,reason:'possible_stop_or_missing_track',winnerSide:null,...advisory};
   active.gaps.push(gap);result.push(gap);
  }
  return copy(result);
 }
 function report(){
  return copy({counts,departures,serves,reviews,open:active?.id??null,
   officialScore:null,confirmedPoints:0,...advisory});
 }
 return {push,report};
}
module.exports={createRigRallies};
