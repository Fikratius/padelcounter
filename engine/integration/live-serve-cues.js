'use strict';
// Causal advisory service departure cue. No expected server, score or
// future sample can establish the candidate. A departure is not a serve proof.
const {createObserver}=require('../vision/rig-game');
const {serveWindows}=require('../vision/serve-windows');
const {uniqueStereo}=require('../vision/ray-flight');
const norm=a=>Math.hypot(...a),dist=(a,b)=>norm(a.map((x,j)=>x-b[j]));
function flight(rows){
 if(rows.length<3||rows.at(-1).t-rows[0].t<.039||rows.at(-1).t-rows[0].t>.18||rows.some((q,i)=>i&&(q.t-rows[i-1].t>.061||dist(q.xyz,rows[i-1].xyz)>45*(q.t-rows[i-1].t)+.12)))return null;
 const t=rows[0].t,dt=rows.map(q=>q.t-t),n=dt.length,m=dt.reduce((s,x)=>s+x,0)/n,d=dt.reduce((s,x)=>s+(x-m)**2,0);
 const xyz=rows.map((q,i)=>q.xyz.map((x,j)=>x+(j===2?4.905*dt[i]**2:0))),v=[0,1,2].map(j=>xyz.reduce((s,q,i)=>s+(dt[i]-m)*q[j],0)/d),p=[0,1,2].map(j=>xyz.reduce((s,q)=>s+q[j],0)/n-v[j]*m);
 const error=Math.max(...xyz.map((q,i)=>dist(q,p.map((x,j)=>x+dt[i]*v[j])))),side=Math.sign(p[1]-10);
 if(error>.18||p[0]<0||p[0]>10||Math.abs(p[1]-10)<6.65||p[1]<0||p[1]>20||p[2]<.03||p[2]>1.35||norm(v)<4||norm(v)>35||-side*v[1]<4)return null;
 return {t,xyz:p,side,velocity:v,fitResidual:error};
}
function createLiveServeCues({rig=null}={}){
 const ingest=rig&&createObserver({mountSide:rig.mountSide,start:0,end:Infinity},{...rig,rolling:true});
 const cursor={};
 function fromRig(f){
  // The net stream supplies anonymous feet, without player tracklet IDs.
  // Reuse the PARI detector on measured positions available at this tick.
  const candidates=f.candidates.filter(r=>Array.isArray(r.direction)).map(r=>{
   const n=Math.hypot(...r.direction);
   return {...r,direction:r.direction.map(d=>d/n)};
  });
  const {ball,poses}=ingest([{...f,candidates}]);
  if(!ball.length||ball.at(-1).t!==f.t)return null;
  if(cursor.first!==ball[0]||cursor.firstPose!==poses[0]){
   cursor.ball=null;cursor.first=ball[0];cursor.firstPose=poses[0];
  }
  const cue=serveWindows(ball,poses,null,cursor).at(-1);
  if(!cue||cue.observedUntil!==f.t||cue.start-lastCandidate<.55)return null;
  const first=ball.find(p=>p.t===cue.start);
  const xyz=first?.d>0?[5+first.d*Math.tan(first.h),10+cue.side*first.d,first.z]:null;
  return {kind:'serve_departure_candidate',source:'serve_windows',t:cue.start,
   readyAt:f.readyAt,side:cue.side,observationIds:cue.rayIds,xyz,
   retryOf:cue.attempts.length>1?cue.attempts[0].start:null,
   confirmed:false,identityCertified:false,scoreEligible:false,legal:null,attempt:null};
 }
 let last=-Infinity,previousPlayers=null,ball=[],contexts=[],lastCandidate=-Infinity;
 const tracks=new Map(),slow=new Map(),events=[],counts={departures:0,missingContext:0,incomingAlternative:0,candidates:0};
 function direct(f){
  if(!Number.isFinite(f.t)||f.t<=last||!Number.isFinite(f.readyAt)||f.readyAt<f.t)throw Error('invalid serve cue clock');
  last=f.t;const p=f.players;
  if(p&&Number.isFinite(p.readyAt)&&p.readyAt<=f.readyAt&&p.t<=f.t&&p.t!==previousPlayers&&Array.isArray(p.players)){
   previousPlayers=p.t;contexts.push(p);
   for(const q of p.players){if(q.trackletId==null||!Array.isArray(q.xy)||q.xy.length!==2)continue;
    const old=tracks.get(q.trackletId),dt=old?p.t-old.t:0;
    if(dt>=.01&&dt<=.65&&dist(q.xy,old.xy)/dt<=1.2)slow.set(q.trackletId,p.t);
    tracks.set(q.trackletId,{t:p.t,xy:q.xy});
   }
  }
  contexts=contexts.filter(p=>f.t-p.t<=1.8);
  for(const [k,q] of tracks)if(f.t-q.t>2){tracks.delete(k);slow.delete(k);}
  ball=ball.filter(q=>f.t-q.t<=1.6);
  const rs=(f.candidates??[]).filter(r=>r.readyAt<=f.readyAt&&!r.predicted&&r.provenance==='input_ray');
  if(rs.length!==2||rs[0].camera===rs[1].camera)return null;
  const st=uniqueStereo(rs);if(!st||st.sigma>.35)return null;
  ball.push({t:f.t,xyz:st.xyz});
  const q=flight(ball.slice(-3));if(!q||q.t-lastCandidate<.55)return null;
  counts.departures++;
  const pc=contexts.filter(p=>p.t<=q.t&&q.t-p.t<=.26&&p.players.length===4&&p.players.filter(x=>x.side===-1).length===2).at(-1);
  const near=pc?.players.filter(p=>p.side===q.side).map(p=>({p,d:dist(p.xy,q.xyz.slice(0,2))})).sort((a,b)=>a.d-b.d);
  const a=near?.[0],slowAt=slow.get(a?.p.trackletId);
  if(!a||near.length!==2||a.d>1.8||near[1].d-a.d<.35||Math.abs(a.p.xy[1]-10)<6.65||!Number.isFinite(slowAt)||slowAt>q.t||q.t-slowAt>1.6||!pc.players.some(p=>p.side===-q.side&&(p.xy[0]-5)*(a.p.xy[0]-5)<0&&Math.abs(p.xy[1]-10)>=4)){counts.missingContext++;return null;}
  // A prior approach from the net to the server is a competing live
  // return explanation, not proof that the service was illegal.
  const pre=ball.filter(b=>b.t<q.t&&q.t-b.t<=.65&&Math.sign(b.xyz[1]-10)===q.side);
  let incoming=false;
  for(let i=1;i<pre.length;i++){const u=pre[i-1],v=pre[i],dt=v.t-u.t;if(dt>.12||dt<.009)continue;if(q.side*(v.xyz[1]-u.xyz[1])/dt>3&&dist(v.xyz.slice(0,2),a.p.xy)<2.8)incoming=true;}
  const e={...q,readyAt:f.readyAt,serverXY:a.p.xy,playerTracklet:a.p.trackletId,kind:incoming?'incoming_rally_or_serve_review':'serve_departure_candidate',confirmed:false,identityCertified:false,scoreEligible:false,legal:null,attempt:null};
  counts[incoming?'incomingAlternative':'candidates']++;lastCandidate=q.t;events.push(e);return e;
 }
 function push(f){
  const cue=direct(f);
  const fallback=ingest?fromRig(f):null;
  if(cue||!fallback)return cue;
  lastCandidate=fallback.t;
  counts.candidates++;events.push(fallback);
  return fallback;
 }
 return {push,report:()=>({counts:{...counts},events:events.slice(),scoreEligible:false})};
}
module.exports={createLiveServeCues,flight};
