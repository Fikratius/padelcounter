'use strict';
// Causal advisory ending detector. A behavioral stop is not a terminal
// contact, and no inferred winner enters the confirmed scoreboard here.
const {uniqueStereo,valid}=require('../vision/ray-flight');
const norm=a=>Math.hypot(...a),dist=(a,b)=>norm(a.map((x,j)=>x-b[j])),side=y=>Math.sign(y-10);
const finite=Number.isFinite;
function createPointEnding({mode='strict',quietSpeed=.8,quietDuration=.6,motionTimeout=.35,maxMotionAge=2.2,minPlayers=3,minQuietSamples=3,activityAge=3}={}){
 if(!['strict','proposal'].includes(mode))throw Error('unknown point ending mode');
 const proposal=mode==='proposal';
 let last=-Infinity,lastPlayers=-Infinity,previous=new Map(),quietSince=null,activityAt=-Infinity,quietSamples=0;
 let playerMotion=[];
 let prev=null,ballMotion=[],lastMotion=null,lastEmitted=-Infinity,pending=null;
 const events=[],counts={frames:0,validPlayerSamples:0,quietSamples:0,motionPairs:0,candidates:0,continuedMotionVeto:0,unresolved:0};
 function players(p,t,asOf){
  if(!p||!finite(p.t)||!finite(p.readyAt)||p.readyAt>asOf||p.t>t||t-p.t>.65){quietSince=null;quietSamples=0;return;}
  if(p.t<=lastPlayers)return;
  lastPlayers=p.t;const current=new Map();
  for(const q of p.players??[])if(q.observed!==false&&q.trackletId!=null&&Array.isArray(q.xy)&&q.xy.length===2&&q.xy.every(finite)&&[-1,1].includes(q.side))current.set(q.trackletId,{...q,t:p.t});
  const speeds=[];
  for(const [id,q] of current){
   const old=previous.get(id),dt=old?q.t-old.t:0;
   if(dt>=.01&&dt<=.65&&old.side===q.side){const v=dist(old.xy,q.xy)/dt;if(v<=8)speeds.push({side:q.side,v});}
  }
  previous=current;
  if(speeds.length<minPlayers||new Set(speeds.map(q=>q.side)).size!==2){quietSince=null;quietSamples=0;return;}
  counts.validPlayerSamples++;
  const peak=Math.max(...speeds.map(q=>q.v));
  if(proposal){
   // A player can keep walking to fetch the ball after the rally ends.
   // Track a robust group speed; missing detections are never zero speed.
   const vs=speeds.map(q=>q.v).sort((a,b)=>a-b);
   playerMotion.push({t:p.t,speed:(vs[Math.floor((vs.length-1)/2)]+vs[Math.floor(vs.length/2)])/2});
   playerMotion=playerMotion.filter(q=>p.t-q.t<=4);
  }
  if(peak>=1.5)activityAt=p.t;
  if(peak<=quietSpeed){quietSince??=p.t;quietSamples++;counts.quietSamples++;}
  else{quietSince=null;quietSamples=0;}
 }
 function rank(e,t){
  const recent=playerMotion.filter(q=>q.t>=e.lastMotion&&t-q.t<=.65);
  const before=playerMotion.filter(q=>q.t<e.lastMotion&&e.lastMotion-q.t<=1.5);
  const peak=before.length?Math.max(...before.map(q=>q.speed)):null;
  const speed=recent.length?recent.reduce((s,q)=>s+q.speed,0)/recent.length:null;
  const slowdown=speed!==null&&peak!==null&&peak>=.8?Math.max(0,1-speed/peak):null;
  const quiet=quietSince!==null&&quietSamples>=minQuietSamples&&t-quietSince>=quietDuration;
  // Transparent ordering heuristic for review, not a probability.
  const rankingScore=.25*Math.min(1,e.ballMotionSamples/12)+.15*Number(e.sideObservations.length===2)
    +.35*(slowdown??0)+.25*Number(quiet);
  return {rankingScore,evidence:{quiet,groupSpeed:speed,slowdown,postMotionSamples:recent.length}};
 }
 function push(f){
  if(!finite(f.t)||f.t<=last||!finite(f.readyAt)||f.readyAt<f.t)throw Error('invalid ending clock');
  last=f.t;counts.frames++;players(f.players,f.t,f.readyAt);
  const rs=(f.candidates??[]).filter(r=>valid(r)&&r.provenance==='input_ray'&&r.readyAt<=f.readyAt&&r.readyAt>=f.t&&!r.predicted);
  const q=rs.length===2&&rs[0].camera!==rs[1].camera?uniqueStereo(rs):null;
  if(q&&q.sigma<=.35){
   const b={t:f.t,xyz:q.xyz,sigma:q.sigma},dt=prev?b.t-prev.t:0;
   if(dt>=.009&&dt<=.12){
    const v=dist(b.xyz,prev.xyz)/dt;
    if(v>=2&&v<=35){
     counts.motionPairs++;lastMotion=b;ballMotion.push(b);
     if(pending&&b.t>pending.lastMotion+.12){counts.continuedMotionVeto++;pending=null;}
    }
   }
   prev=b;
  }
  ballMotion=ballMotion.filter(q=>f.t-q.t<=3);
  if(!proposal&&pending&&quietSince===null){pending=null;counts.continuedMotionVeto++;}
  if(pending&&f.t>=pending.detectedAt+.25){
   const e={...pending,id:'ending:'+events.length,readyAt:f.readyAt,status:'point_end_candidate',winnerSide:null,reason:'player_quiet_after_ball_motion',confirmed:false,scoreEligible:false};
   if(proposal)Object.assign(e,{reason:'motion_break_after_activity',...rank(e,f.t)});
   events.push(e);counts.candidates++;counts.unresolved++;lastEmitted=e.detectedAt;pending=null;return e;
  }
  const quiet=quietSince!==null&&quietSamples>=minQuietSamples&&f.t-quietSince>=quietDuration;
  if(!pending&&lastMotion&&(proposal||quiet)&&f.t-lastMotion.t>=motionTimeout&&f.t-lastMotion.t<=maxMotionAge&&f.t-activityAt<=activityAge&&ballMotion.length>=4&&lastMotion.t>lastEmitted&&f.t-lastEmitted>=2){
   pending={start:Math.max(lastMotion.t-.15,0),end:f.t,t:lastMotion.t,detectedAt:f.t,lastMotion:lastMotion.t,quietSince,ballMotionSamples:ballMotion.length,sideObservations:[...new Set(ballMotion.map(q=>side(q.xyz[1])))],alternatives:['point_finished','serve_fault_or_let','unobserved_continuation','preparation']};
  }
  return null;
 }
 return {push,report:()=>({counts:{...counts},events:events.slice(),confirmedPoints:0,scoreEligible:false})};
}
module.exports={createPointEnding};
