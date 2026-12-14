'use strict';
// Recording-wide advisory segmentation. Missing vision never proves dead ball.
const finite=Number.isFinite,side=y=>Math.sign(y-10),dist=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]));
const validPlayer=p=>Array.isArray(p?.xy)&&p.xy.length===2&&p.xy.every(finite)&&p.xy[0]>=0&&p.xy[0]<=10&&p.xy[1]>=0&&p.xy[1]<=20&&[-1,1].includes(p.side)&&side(p.xy[1])===p.side;
function createRallySegmentation({quietSeconds=.8,playerMaxGap=.35,ballMaxGap=.12}={}){
 let last=-Infinity,watermark=-Infinity,frames=0,phase='unknown',previousPlayers=null,quietSince=null,quietProof=[],prevBall=null,lastBall=null,active=null,lastMap=null,mapCandidate=null;
 const events=[],attempts=[],intervals=[],counts={};let interval=null;
 const emit=(kind,t,readyAt,extra={})=>{const e={id:'seg:'+events.length,kind,t,readyAt,...extra,confirmed:false,scoreEligible:false,source:'rally_segmentation_advisory'};events.push(e);counts[kind]=(counts[kind]??0)+1;return e;};
 function setPhase(next,t){if(phase===next)return;if(interval){interval.end=t;intervals.push(interval);}phase=next;interval={phase,start:t,end:null};}
 function updatePlayers(p,t,asOf){
  if(!p||!finite(p.t)||p.t>t||t-p.t>playerMaxGap||!Array.isArray(p.players)||p.players.length!==4||!p.players.every(validPlayer)||p.players.filter(q=>q.side===-1).length!==2){quietSince=null;quietProof=[];previousPlayers=null;mapCandidate=null;return;}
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
 function push(f){
  if(!finite(f.t)||f.t<=last||!finite(f.readyAt)||f.readyAt<f.t)throw Error('invalid segmentation clock');
  if(last===-Infinity)interval={phase,start:f.t,end:null};
  last=f.t;watermark=Math.max(watermark,f.readyAt);frames++;
  updatePlayers(f.players,f.t,watermark);
  const q=f.selected,ball=q&&q.observed===true&&Array.isArray(q.xyz)&&q.xyz.length===3&&q.xyz.every(finite)&&finite(q.sigma)&&q.sigma<=.35&&Array.isArray(q.observationIds)&&q.observationIds.length===2&&new Set(q.observationIds).size===2&&q.trackId!==null&&q.trackId!==undefined?{t:f.t,xyz:q.xyz.slice(),id:q.trackId,ids:q.observationIds.slice()}:null;
  const old=prevBall,dt=ball&&old?ball.t-old.t:Infinity;
  const linked=ball&&old&&ball.id===old.id&&dt>0&&dt<=ballMaxGap;
  const v=linked?ball.xyz.map((x,i)=>(x-old.xyz[i])/dt):null;
  const moving=v&&Math.hypot(...v)>=2&&Math.hypot(...v)<=45;
  const quiet=quietSince!==null&&f.t-quietSince>=quietSeconds;
  if(quiet&&(!lastBall||f.t-lastBall.t>=quietSeconds)&&!moving&&phase!=='pause_candidate'){
   emit('pause_candidate',f.t,watermark,{quietSince,playerEvidence:quietProof.slice(),lastBallTime:lastBall?.t??null,alternatives:['between_points','between_attempts','unobserved_live_rally']});
   if(active&&!active.endCandidate){active.endCandidate={earliest:active.lastMotion??active.start,latest:f.t};emit('rally_end_candidate',f.t,watermark,{attemptId:active.id,terminalInterval:active.endCandidate,winner:null});}
   setPhase('pause_candidate',f.t);
  }
  // Serve cue requires prior quiet formation, observed departure near a
  // player behind the service line, and an opposite diagonal receiver.
  if(moving&&Math.hypot(...v)>=4&&phase==='pause_candidate'&&quiet&&previousPlayers){
   const s=side(old.xyz[1]),p=previousPlayers.players.filter(p=>p.side===s&&Math.abs(p.xy[1]-10)>=6.95&&dist(p.xy,old.xyz.slice(0,2))<=1.2).sort((a,b)=>dist(a.xy,old.xyz.slice(0,2))-dist(b.xy,old.xyz.slice(0,2)));
   const receiver=p.length===1&&previousPlayers.players.some(r=>r.side===-s&&(r.xy[0]-5)*(p[0].xy[0]-5)<0&&Math.abs(r.xy[1]-10)>=4);
   if(p.length===1&&receiver&&old.xyz[2]<=1.35&&v[1]*s<=-3){
    const e=emit('serve_attempt_candidate',old.t,watermark,{side:s,court:p[0].xy[0]<5?(s===-1?'left':'right'):(s===-1?'right':'left'),trackId:ball.id,observationIds:[...old.ids,...ball.ids],playerSampleTime:previousPlayers.t,playerId:p[0].id??null,legal:null,attempt:null});
    active={id:e.id,start:e.t,side:s,trackId:ball.id,lastMotion:f.t,crossing:null,endCandidate:null};attempts.push(active);setPhase('serve_candidate',f.t);
   }
  }
  if(moving&&active&&ball.id===active.trackId&&phase!=='pause_candidate'){
   active.lastMotion=f.t;
   if(!active.crossing&&side(old.xyz[1])===active.side&&side(ball.xyz[1])===-active.side){
    active.crossing=f.t;emit('rally_start_candidate',f.t,watermark,{attemptId:active.id,trackId:ball.id,observationIds:[...old.ids,...ball.ids],serveLegality:null});setPhase('rally_candidate',f.t);
   }
  }
  if(ball){prevBall=ball;lastBall=ball;}
  else if(prevBall&&f.t-prevBall.t>ballMaxGap)prevBall=null;
  if((phase==='serve_candidate'||phase==='rally_candidate')&&lastBall&&f.t-lastBall.t>.5){
   emit('tracking_gap',f.t,watermark,{attemptId:active?.id??null,lastBallTime:lastBall.t,alternatives:['live','point_finished','serve_fault_or_let']});setPhase('uncertain',f.t);
  }
 }
 function report(){return {frames,phase,events:JSON.parse(JSON.stringify(events)),attempts:JSON.parse(JSON.stringify(attempts)),intervals:[...intervals,...(interval?[{...interval,end:last}]:[])],counts:{...counts},officialScore:null,scoreEligible:false,limitations:['Position-only player proposals cannot establish player identities or legal service.','Pause and rally boundaries are candidates, never certified points.','No future reference winners are used.']};}
 return {push,report};
}
module.exports={createRallySegmentation};
