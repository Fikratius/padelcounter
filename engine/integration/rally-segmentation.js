'use strict';
// Recording-wide advisory segmentation. Missing vision never proves dead ball.
const {uniqueStereo,valid,ray}=require('../vision/ray-flight');
const finite=Number.isFinite,side=y=>Math.sign(y-10),dist=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]));
const available=(q,t,asOf,maxAge)=>q&&finite(q.t)&&q.t<=t&&t-q.t<=maxAge&&finite(q.readyAt)&&q.readyAt>=q.t&&q.readyAt<=asOf;
const freshRays=f=>(f.candidates??[]).filter(r=>valid(r)&&r.provenance==='input_ray'&&!r.predicted&&r.readyAt>=f.t&&r.readyAt<=f.readyAt);

// Mono supports a short gap along an already anchored flight. Do not recover
// depth, reset the anchor clock, or infer a crossing/contact from a bearing.
function supportsFlight(r,anchor,v,t){
 const dt=t-anchor.t;
 if(!v||dt<=0||dt>.22||r.side!==side(anchor.xyz[1]))return false;
 const {origin,direction}=ray(r);
 const p=anchor.xyz.map((x,j)=>x+dt*v[j]-(j===2?4.905*dt*dt:0));
 if(side(p[1])!==r.side)return false;
 const depth=p.reduce((sum,x,j)=>sum+(x-origin[j])*direction[j],0);
 return depth>0&&dist(p,origin.map((x,j)=>x+depth*direction[j]))<=.08+dt*.65;
}
const validPlayer=p=>Array.isArray(p?.xy)&&p.xy.length===2&&p.xy.every(finite)&&p.xy[0]>=0&&p.xy[0]<=10&&p.xy[1]>=0&&p.xy[1]<=20&&[-1,1].includes(p.side)&&side(p.xy[1])===p.side;
function createRallySegmentation({quietSeconds=.8,playerMaxGap=.65,ballMaxGap=.12,checkDepartureUncertainty=false}={}){
 let last=-Infinity,watermark=-Infinity,frames=0,phase='unknown',previousPlayers=null,quietSince=null,quietProof=[],prevBall=null,lastBall=null,active=null,lastMap=null,mapCandidate=null;
 const events=[],attempts=[],intervals=[],counts={};let interval=null;
 let lastVelocity=null,monoAt=-Infinity,firstFlight=null,priorDeparture=null,exchangePrev=null;
 let lastServe=-Infinity,lastEnd=-Infinity,lastCueTime=-Infinity,lastMoving=-Infinity,racket=null,swing=null;
 const emit=(kind,t,readyAt,extra={})=>{const e={id:'seg:'+events.length,kind,t,readyAt,...extra,confirmed:false,scoreEligible:false,source:'rally_segmentation_advisory'};events.push(e);counts[kind]=(counts[kind]??0)+1;return e;};
 function setPhase(next,t){if(phase===next)return;if(interval){interval.end=t;intervals.push(interval);}phase=next;interval={phase,start:t,end:null};}
 function updatePlayers(p,t,asOf){
  if(!p||!finite(p.t)||p.t>t||t-p.t>playerMaxGap||(p.readyAt!=null&&(!finite(p.readyAt)||p.readyAt>asOf||p.readyAt<p.t))||!Array.isArray(p.players)||p.players.length!==4||!p.players.every(validPlayer)||p.players.filter(q=>q.side===-1).length!==2){quietSince=null;quietProof=[];previousPlayers=null;mapCandidate=null;return;}
  if(previousPlayers&&p.t===previousPlayers.t)return;
  const old=previousPlayers;previousPlayers=p;
  const dt=old?p.t-old.t:Infinity;
  // Match positions by exhaustive assignment within each half. This measures
  // collective motion, not stable player identities.
  let speed=Infinity;
  if(dt>0&&dt<=playerMaxGap){
   const speeds=[];for(const s of [-1,1]){const a=old.players.filter(q=>q.side===s),b=p.players.filter(q=>q.side===s);const d0=[dist(a[0].xy,b[0].xy),dist(a[1].xy,b[1].xy)],d1=[dist(a[0].xy,b[1].xy),dist(a[1].xy,b[0].xy)];speeds.push(...(d0[0]+d0[1]<=d1[0]+d1[1]?d0:d1).map(d=>d/dt));}speed=Math.max(...speeds);
  }
  if(speed<=.65){quietSince??=old.t;quietProof.push('players:'+p.t);quietProof=quietProof.slice(-16);}else{quietSince=null;quietProof=[];}
  // Stable team IDs must come from an independent association module.
  // Position-only archives cannot determine side changes.
  const roster=p.players.every(q=>typeof q.id==='string'&&q.id&&[0,1].includes(q.team))&&new Set(p.players.map(q=>q.id)).size===4&&p.players.filter(q=>q.team===0).length===2;
  const near=p.players.filter(q=>q.side===-1);
  if(!roster||near[0].team!==near[1].team){mapCandidate=null;return;}
  const team=near[0].team;
  if(!mapCandidate||mapCandidate.team!==team||dt>playerMaxGap)mapCandidate={team,start:p.t,ids:p.players.map(q=>q.id).sort().join('/')};
  if(mapCandidate.ids!==p.players.map(q=>q.id).sort().join('/')){mapCandidate=null;return;}
  if(p.t-mapCandidate.start>=.6&&(lastMap===null||lastMap!==team)){
   if(lastMap!==null)emit('side_change_candidate',mapCandidate.start,asOf,{nearTeam:team,playerSampleTime:p.t,previousNearTeam:lastMap});
   lastMap=team;
  }
 }
 function startServe(t,now,s,trackId,info){
  if(t-lastServe<.55||t<=lastEnd)return;
  if(active&&!active.endCandidate&&active.startCandidate!=null&&now-active.lastMotion<.8){
   emit('serve_or_return_candidate',t,watermark,{attemptId:active.id,side:s});
   return;
  }
  lastServe=t;priorDeparture=null;
  const e=emit('serve_attempt_candidate',t,watermark,{side:s,trackId,...info,legal:null,attempt:null});
  active={id:e.id,start:t,side:s,trackId,lastMotion:now,crossing:null,endCandidate:null,serveObserved:true,identityCertified:false};
  attempts.push(active);setPhase('serve_candidate',now);
 }
 function finish(t,now,reason,details={}){
  if(t<=lastCueTime)return;
  lastCueTime=t;
  const linked=active&&!active.endCandidate&&t>=active.start&&t-active.lastMotion<=3;
  if(!linked){
   if(t>lastEnd+.5)emit('unlinked_end_candidate',t,watermark,{reason,winner:null,...details});
   return;
  }
  active.endCandidate={earliest:t,latest:now};
  emit('rally_end_candidate',t,watermark,{attemptId:active.id,terminalInterval:active.endCandidate,
   reason,winner:null,conditionalWinnerSide:null,...details});
  priorDeparture=null;lastEnd=now;
  setPhase('end_candidate',now);
 }
 function departure(d,now){
  // Two inward flights from opposite halves can reveal an exchange even
  // when the first serve is missing. Different fragments may be different
  // balls, so keep that alternative and never impute a legal service.
  const a=priorDeparture;
  if(a&&a.side===d.side&&d.t-a.t<.3)return;
  priorDeparture=d;
  if(!a||a.side===d.side||d.t-a.t<.18||d.t-a.t>2.5||
     dist(a.xyz,d.xyz)>45*(d.t-a.t)+.3)return;
  const context={
   departures:[a,d],identityCertified:false,
   racketCandidate:racket&&racket.t>=a.t-.2&&racket.t<=now?racket.t:null,
   swingCandidate:swing&&swing.t>=a.t-.2&&swing.t<=now?swing.t:null,
   alternatives:['same_ball_exchange','different_balls','practice_or_preparation']
  };
  if(!active||active.endCandidate||now-active.lastMotion>2.5){
   const id='exchange:'+events.length;
   active={id,start:a.t,side:null,trackId:null,lastMotion:now,crossing:null,endCandidate:null,serveObserved:false,identityCertified:false};
   attempts.push(active);
  }
  if(!active.startCandidate){
   active.startCandidate=now;
   emit('rally_start_candidate',a.t,watermark,{attemptId:active.id,serveObserved:active.serveObserved,
    serveLegality:null,reason:'opposing_inward_flights',...context});
  }
  active.lastMotion=now;
  emit('exchange_candidate',d.t,watermark,{attemptId:active.id,...context});
  setPhase('rally_candidate',now);
 }
 function push(f){
  if(!finite(f.t)||f.t<=last||!finite(f.readyAt)||f.readyAt<f.t)throw Error('invalid segmentation clock');
  if(last===-Infinity)interval={phase,start:f.t,end:null};
  const offset=events.length;
  last=f.t;watermark=Math.max(watermark,f.readyAt);frames++;
  updatePlayers(f.players,f.t,watermark);
  const q=f.selected,rs=freshRays(f);
  let ball=q&&q.observed===true&&!q.predicted&&Array.isArray(q.xyz)&&q.xyz.length===3&&q.xyz.every(finite)&&finite(q.sigma)&&q.sigma>=0&&q.sigma<=.35&&Array.isArray(q.observationIds)&&q.observationIds.length===2&&new Set(q.observationIds).size===2&&q.trackId!=null?{t:f.t,xyz:q.xyz.slice(),sigma:q.sigma,id:q.trackId,ids:q.observationIds.slice()}:null;
  // Keep the unique directly measured pair as its own advisory movement
  // witness. MHT track IDs can change across fragments and must not hide
  // consecutive measured departures. No new identity certificate.
  const st=rs.length===2&&rs[0].camera!==rs[1].camera?uniqueStereo(rs):null;
  const direct=st&&st.sigma<=.35?{t:f.t,xyz:st.xyz,sigma:st.sigma,id:null,ids:rs.map(r=>r.observationId).filter(x=>x!=null)}:null;
  if(!ball&&direct)ball=direct;
  const old=prevBall,dt=ball&&old?ball.t-old.t:Infinity;
  const linked=ball&&old&&ball.id===old.id&&dt>0&&(dt<=ballMaxGap+1e-8||
   (dt<=.22&&monoAt>old.t&&f.t-monoAt<=ballMaxGap&&lastVelocity&&
    dist(ball.xyz,old.xyz.map((x,j)=>x+lastVelocity[j]*dt-(j===2?4.905*dt*dt:0)))<=.30));
  const v=linked?ball.xyz.map((x,i)=>(x-old.xyz[i])/dt):null;
  const moving=v&&Math.hypot(...v)>=2&&Math.hypot(...v)<=45;
  if(!ball&&old&&rs.length===1&&supportsFlight(rs[0],old,lastVelocity,f.t)&&
     (!q?.observed||(old.id===q.trackId&&q.observationIds?.length===1&&q.observationIds[0]===rs[0].observationId))){
   if(monoAt<=old.t)emit('mono_support_candidate',f.t,watermark,{trackId:old.id,
    anchorTime:old.t,observationId:rs[0].observationId??null,identityCertified:false});
   monoAt=f.t;
   // A compatible mono ray supports continuation only while the
   // original stereo anchor is fresh. It cannot reset depth or prove
   // a new strike, crossing or terminal contact.
   if(active?.startCandidate!=null&&!active.endCandidate&&f.t-active.lastMotion<=.5)active.lastMotion=f.t;
  }
  // A recovered mono flight can support the continuity of an already
  // open exchange, but never opens a rally or certifies a contact.
  const rec=f.recoveryCue;
  if(active?.startCandidate!=null&&!active.endCandidate&&old&&lastVelocity&&rs.length===1&&
     rec?.confirmed===false&&rec.scoreEligible===false&&rec.observed===false&&rec.t===f.t&&rec.readyAt<=watermark&&
     rec.observationId===rs[0].observationId&&rec.side===side(old.xyz[1])&&rec.side===rs[0].side&&
     f.t-old.t>0&&f.t-old.t<=.5&&f.t-active.lastMotion<=.5&&
     dist(rec.xyz,old.xyz.map((x,j)=>x+(f.t-old.t)*lastVelocity[j]-(j===2?4.905*(f.t-old.t)**2:0)))<=.35){
   active.lastMotion=f.t;monoAt=f.t;
   emit('recovered_mono_continuation',f.t,watermark,{attemptId:active.id,observationId:rec.observationId,model:rec.source,identityCertified:false});
  }
  const sc=f.serveCue;
  const rigServe=sc?.source==='serve_windows';
  if(available(sc,f.t,watermark,rigServe ? .66 : .25)&&sc.kind==='serve_departure_candidate'&&[-1,1].includes(sc.side)){
   const retry=rigServe&&active&&active.start===sc.retryOf&&
      !active.estimatedOutcome&&!active.startCandidate&&sc.side===active.side;
   if(retry){
    emit('serve_retry_candidate',sc.t,watermark,{attemptId:active.id,observationIds:sc.observationIds});
    active.lastMotion=f.t;lastServe=sc.t;active.trackId=ball?.id??null;
    active.endCandidate=null;setPhase('serve_candidate',f.t);
   }else startServe(sc.t,f.t,sc.side,ball?.id??null,{reason:sc.kind,playerTracklet:sc.playerTracklet??null,
      ...(rigServe?{observationIds:sc.observationIds}:{})});
   if(rigServe&&active&&lastServe===sc.t&&sc.xyz?.every(finite)){
    priorDeparture={t:sc.t,side:sc.side,xyz:sc.xyz,trackId:active.trackId,observations:sc.observationIds.length};
   }
  }
  // A conditional handoff preserves the open attempt across cameras.
  // It cannot open an exchange, establish a legal serve or award a point.
  const handoff=f.handoff;
  const link=f.occlusion??(handoff?.source==='delayed_ray_fit'?handoff:null);
  // Associate at release only. A fit never creates a serve, a strike or
  // a new attempt, and must start on this attempt before tracking was lost.
  if(active&&!active.endCandidate&&link&&link.from>=Math.max(active.start,lastServe)&&
     link.from<=active.lastMotion+.5&&link.to<=f.t&&link.readyAt===watermark&&
     link.scoreEligible===false&&link.confirmed===false&&rs.length&&rs.every(r=>r.side===link.side)&&
     (!ball||side(ball.xyz[1])===link.side)){
   active.lastMotion=f.t;active.trackId=ball?.id??link.toTrackId;
   monoAt=f.t;
   if(phase==='uncertain')setPhase(active.startCandidate?'rally_candidate':'serve_candidate',f.t);
   emit(f.occlusion?'recovered_flight_candidate':'net_crossing_candidate',link.t,watermark,
    {attemptId:active.id,side:link.side,trackId:active.trackId,from:link.from,to:link.to,
     observationIds:link.observationIds,identityCertified:false});
  }
  if(!link&&active&&!active.endCandidate&&handoff?.status==='conditional_clear_crossing'&&
     handoff.t>active.start&&handoff.t>active.lastMotion-.5&&
     f.t-active.lastMotion<=.65&&handoff.readyAt<=watermark&&ball&&side(ball.xyz[1])===handoff.side){
   active.lastMotion=f.t;active.trackId=ball.id;
   emit('net_crossing_candidate',handoff.t,watermark,{attemptId:active.id,side:handoff.side,
    trackId:ball.id,observationIds:handoff.observationIds,identityCertified:false});
  }
  if(available(f.racketCue,f.t,watermark,.25)&&f.racketCue.status==='supported_unverified')racket=f.racketCue;
  for(const s of f.swingCues??[])if(available(s,f.t,watermark,.5)&&s.kind==='pose_swing_candidate')swing=s;
  const quiet=quietSince!==null&&f.t-quietSince>=quietSeconds;
  if(quiet&&f.t-Math.max(lastBall?.t??-Infinity,monoAt,lastServe)>=quietSeconds&&!moving&&phase!=='pause_candidate'){
   emit('pause_candidate',f.t,watermark,{quietSince,playerEvidence:quietProof.slice(),lastBallTime:lastBall?.t??null,alternatives:['between_points','between_attempts','unobserved_live_rally']});
   if(active&&!active.endCandidate&&f.t-active.lastMotion<=3)finish(active.lastMotion,f.t,'player_pause');
   setPhase('pause_candidate',f.t);
  }
  // Serve cue requires prior quiet formation, observed departure near a
  // player behind the service line, and an opposite diagonal receiver.
  if(moving&&ball.id!=null&&Math.hypot(...v)>=4&&phase==='pause_candidate'&&quiet&&previousPlayers){
   const s=side(old.xyz[1]),p=previousPlayers.players.filter(p=>p.side===s&&Math.abs(p.xy[1]-10)>=6.95&&dist(p.xy,old.xyz.slice(0,2))<=1.2).sort((a,b)=>dist(a.xy,old.xyz.slice(0,2))-dist(b.xy,old.xyz.slice(0,2)));
   const receiver=p.length===1&&previousPlayers.players.some(r=>r.side===-s&&(r.xy[0]-5)*(p[0].xy[0]-5)<0&&Math.abs(r.xy[1]-10)>=4);
   if(p.length===1&&receiver&&old.xyz[2]<=1.35&&v[1]*s<=-3){
    startServe(old.t,f.t,s,ball.id,{court:p[0].xy[0]<5?(s===-1?'left':'right'):(s===-1?'right':'left'),observationIds:[...old.ids,...ball.ids],playerSampleTime:previousPlayers.t,playerId:p[0].id??null});
   }
  }
  if(moving)lastMoving=f.t;
  if(moving&&active&&!active.endCandidate&&ball.id!=null&&ball.id===active.trackId&&phase!=='pause_candidate'&&f.t-active.lastMotion<1.5){
   if(phase==='uncertain'){
    emit('tracking_resumed_candidate',f.t,watermark,{attemptId:active.id,trackId:ball.id,identityCertified:false});
    setPhase(active.startCandidate?'rally_candidate':'serve_candidate',f.t);
   }
   active.lastMotion=f.t;
   if(!active.startCandidate&&side(old.xyz[1])===active.side&&side(ball.xyz[1])===-active.side){
    active.startCandidate=active.crossing=f.t;emit('rally_start_candidate',f.t,watermark,{attemptId:active.id,trackId:ball.id,observationIds:[...old.ids,...ball.ids],serveObserved:true,serveLegality:null});setPhase('rally_candidate',f.t);
   }
  }
  const eb=direct??ball,eo=exchangePrev;
  if(eb){
   const es=side(eb.xyz[1]),edt=eo?eb.t-eo.t:Infinity;
   const ev=eo&&eb.id===eo.id&&edt>0&&edt<=ballMaxGap+1e-8?eb.xyz.map((x,i)=>(x-eo.xyz[i])/edt):null;
   const speed=ev?Math.hypot(...ev):0;
   if(speed>=2&&speed<=45){
    lastMoving=f.t;
    if(active?.startCandidate!=null&&!active.endCandidate&&f.t-active.lastMotion<=.5)active.lastMotion=f.t;
   }
   // Short apparent reversals near the floor can be stereo depth noise.
   // A new departure must clear the combined endpoint uncertainty.
   const plausible=ev&&(!checkDepartureUncertainty||(eo.xyz[2]>=0&&eb.xyz[2]>=0));
   if(plausible&&speed>=2&&speed<=45&&es&&side(eo.xyz[1])===es&&-ev[1]*es>=3&&Math.abs(ev[1])>=.55*speed){
    if(!firstFlight||firstFlight.side!==es||firstFlight.last!==eo.t)firstFlight={t:eo.t,xyz:eo.xyz,sigma:eo.sigma,side:es,trackId:eo.id,n:1};
    firstFlight.last=eb.t;firstFlight.n++;
    const minTravel=checkDepartureUncertainty?Math.max(.35,2*Math.hypot(firstFlight.sigma,eb.sigma)):.35;
    if(!firstFlight.sent&&firstFlight.n>=3&&eb.t-firstFlight.t>=.039&&Math.abs(eb.xyz[1]-firstFlight.xyz[1])>=minTravel){
     firstFlight.sent=true;
     departure({t:firstFlight.t,xyz:firstFlight.xyz,side:es,trackId:firstFlight.trackId,observations:firstFlight.n},f.t);
    }
   }else firstFlight=null;
   exchangePrev=eb;
  }else if(exchangePrev&&f.t-exchangePrev.t>ballMaxGap+1e-8){exchangePrev=null;firstFlight=null;}
  if(ball){prevBall=ball;lastBall=ball;lastVelocity=moving?v:null;}
  else if(prevBall&&f.t-prevBall.t>.22)prevBall=null;
  const bc=f.bounceCue,ec=f.endingCue;
  if(available(bc,f.t,watermark,.25)&&bc.kind==='double_bounce_candidate'&&
     [-1,1].includes(bc.conditionalWinnerSide)&&bc.firstBounce?.side===-bc.conditionalWinnerSide&&bc.secondBounce?.side===bc.firstBounce.side&&bc.firstBounce.t<bc.t&&bc.secondBounce.t===bc.t){
   finish(bc.t,f.t,bc.kind,{conditionalWinnerSide:bc.conditionalWinnerSide,identityCertified:false});
  }else if(available(ec,f.t,watermark,3.5)&&ec.status==='point_end_candidate'&&
   Math.max(monoAt,lastMoving)<=ec.t+.12&&(!active||active.lastMotion<=ec.t+.12)&&!moving){
   finish(ec.t,f.t,ec.reason,{endingId:ec.id,rankingScore:ec.rankingScore??null});
  }
  if((phase==='serve_candidate'||phase==='rally_candidate')&&f.t-Math.max(lastBall?.t??-Infinity,monoAt,lastServe)>.5){
   emit('tracking_gap',f.t,watermark,{attemptId:active?.id??null,lastBallTime:lastBall?.t??null,alternatives:['live','point_finished','serve_fault_or_let']});setPhase('uncertain',f.t);
  }
  return events.slice(offset);
 }
 // Feedback closes only the matching advisory attempt. Do not recast an
 // estimated outcome as a certified rally boundary or an official score.
 function acceptOutcome(e){
  if(!active||!e||e.id!=='auto:'+active.id||e.source!=='video_estimate'||e.confirmed!==false||e.scoreEligible!==false||
     ![-1,1].includes(e.winnerSide)||!finite(e.t)||e.t<active.start||e.t>last||!finite(e.readyAt)||e.readyAt>watermark||e.readyAt<e.t||
     active.estimatedOutcome)return null;
  active.estimatedOutcome={id:e.id,t:e.t,winnerSide:e.winnerSide,confirmed:false};
  active.endCandidate??={earliest:e.t,latest:last};
  priorDeparture=null;firstFlight=null;lastEnd=last;
  setPhase('end_candidate',last);
  return emit('outcome_linked_candidate',e.t,watermark,{attemptId:active.id,outcomeId:e.id,conditionalWinnerSide:e.winnerSide,identityCertified:false});
 }
 function report(){return {frames,phase,events:JSON.parse(JSON.stringify(events)),attempts:JSON.parse(JSON.stringify(attempts)),intervals:[...intervals,...(interval?[{...interval,end:last}]:[])],counts:{...counts},officialScore:null,scoreEligible:false,limitations:['Position-only player proposals cannot establish player identities or legal service.','Pause and rally boundaries are candidates, never certified points.','No future reference winners are used.']};}
 return {push,acceptOutcome,report,attemptId:()=>active&&!active.endCandidate?active.id:null};
}
module.exports={createRallySegmentation};
