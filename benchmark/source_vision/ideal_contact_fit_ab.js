'use strict';
// Local piecewise ballistic fit from measured stereo fixes only.
// This is an offline diagnostic, not a sensor certificate.
const fs=require('node:fs');
const {fixture}=require('./ideal_trajectory_lab');
const {optics,projectFrame}=require('./optical_recovery_full');
const {uniqueStereo}=require('../../engine/vision/ray-flight');
const {judgeRally}=require('../../engine/rally/fip-rally');
const {contactCandidates}=require('../../engine/vision/contact-candidates');
const norm=x=>Math.hypot(...x),sub=(a,b)=>a.map((x,j)=>x-b[j]);
function fit(rows,t){
 if(rows.length<3||rows.at(-1).t-rows[0].t<.039)return null;
 const ds=rows.map(q=>q.t-t),n=ds.length,m=ds.reduce((a,b)=>a+b,0)/n;
 const d=ds.reduce((a,b)=>a+(b-m)**2,0);if(d<1e-8)return null;
 const y=rows.map((q,i)=>q.xyz.map((x,j)=>x+(j===2?4.905*ds[i]**2:0)));
 const v=[0,1,2].map(j=>y.reduce((a,b,i)=>a+(ds[i]-m)*b[j],0)/d);
 const p=[0,1,2].map(j=>y.reduce((a,b)=>a+b[j],0)/n-m*v[j]);
 const rms=Math.sqrt(y.reduce((a,b,i)=>a+norm(b.map((x,j)=>x-p[j]-ds[i]*v[j]))**2,0)/n);
 return {p,v,rms};
}
function scan(points,people){
 const out=[];
 if(!points.length)return out;
 for(let t=points[0].t+.10;t<=points.at(-1).t-.10;t+=.01){
  const before=points.filter(p=>p.t>=t-.125&&p.t<t-.004);
  const after=points.filter(p=>p.t<=t+.125&&p.t>t+.004);
  if(!before.length||!after.length||t-before.at(-1).t>.041||after[0].t-t>.041)continue;
  const a=fit(before,t),b=fit(after,t);
  if(!a||!b||Math.max(a.rms,b.rms)>.10||norm(sub(a.p,b.p))>.18||norm(a.v)>45||norm(b.v)>45)continue;
  const p=a.p.map((x,j)=>(x+b.p[j])/2),dv=norm(sub(a.v,b.v)),[x,y,z]=p;
  if(dv<3)continue;
  let kind=null;
  if(z>=-.03&&z<=.14&&a.v[2]<-1&&b.v[2]>.5)kind='ground_candidate';
  else if(Math.abs(y-10)<.22&&z>.1&&z<.93&&a.v[1]*b.v[1]<0&&Math.abs(a.v[1])>=2&&Math.abs(b.v[1])>=.5)kind='net_candidate';
  else if((Math.min(x,10-x)<.18&&a.v[0]*b.v[0]<0&&Math.abs(a.v[0])>=2)||(Math.min(y,20-y)<.18&&a.v[1]*b.v[1]<0&&Math.abs(a.v[1])>=2))kind='wall_or_fence_candidate';
  else if(z>=.3&&z<=3.5&&Math.abs(y-10)>.5&&Math.min(x,10-x,y,20-y)>.4&&dv>=3&&people(t).players.some(q=>norm(sub(q.xy,[x,y]))<1.4))kind='possible_racket_candidate';
  if(kind)out.push({kind,t,xyz:p,side:Math.sign(y-10),rank:dv/(.1+a.rms+b.rms+norm(sub(a.p,b.p))),confirmed:false});
 }
 const selected=[];
 for(const p of out.sort((a,b)=>b.rank-a.rank))if(!selected.some(q=>Math.abs(p.t-q.t)<.11))selected.push(p);
 return selected.sort((a,b)=>a.t-b.t);
}
function grade(events,truth){
 const kinds={ground:'ground_candidate',net:'net_candidate',wall:'wall_or_fence_candidate',racket:'possible_racket_candidate'};
 const rows=truth.filter(q=>kinds[q.kind]).map(q=>({kind:q.kind,t:q.t,found:events.some(e=>e.kind===kinds[q.kind]&&Math.abs(e.t-q.t)<=.075&&norm(sub(e.xyz,q.p))<=.5)}));
 return {found:rows.filter(q=>q.found).length,total:rows.length,falseCandidates:events.filter(e=>!truth.some(q=>kinds[q.kind]===e.kind&&Math.abs(e.t-q.t)<=.075&&norm(sub(e.xyz,q.p))<=.5)).length,rows};
}
function conditional(events){
 // Fixture starts with a known near-side service attempt; legal service
 // is NOT inferred from first bounce alone. Counterfactual rule probe.
 const first=events[0];
 if(!first||first.kind!=='ground_candidate'||first.side!==1||first.xyz[0]<5||first.xyz[0]>10||first.xyz[1]<10||first.xyz[1]>16.975)return {status:'review',reason:'first_service_bounce_missing',winnerSide:null};
 const seq=[];
 for(const e of events.slice(1)){
  const kind={ground_candidate:'ground',net_candidate:'net_ball',wall_or_fence_candidate:'wall',possible_racket_candidate:'racket'}[e.kind];
  if(!kind)return {status:'review',winnerSide:null};
  // This lab only has end-glass contacts; other wall/fence ambiguous.
  if(kind==='wall'&&(Math.min(e.xyz[1],20-e.xyz[1])>.18||e.xyz[2]>2.9))return {status:'review',winnerSide:null};
  seq.push({...e,kind,confirmed:true,ballId:'synthetic-conditional',legalContact:true});
 }
 if(!seq.some(e=>e.kind==='racket'))return {status:'review',reason:'return_missing',winnerSide:null};
 return judgeRally({lastHitter:-1,ballId:'synthetic-conditional',initialBounces:1,initialCrossed:true,coverageComplete:true,events:seq});
}
function main(out){
 const api=optics(),cs=api.makeSwoosh14(.12,25),results=[];
 for(const fps of [50,100])for(const offset of [0,-1.7,1.7])for(const name of ['net','wall','double','contra']){
  const f=fixture(name,offset),oracle=[],stereo=[];
  for(let i=0;i<=Math.round(f.duration*fps);i++){
   const t=i/fps,p=f.xyz(t);
   oracle.push({t,xyz:p,readyAt:t});
   const q=uniqueStereo(projectFrame(api,cs,p,f.people(t),t).qualified);
   if(q)stereo.push({t,xyz:q.xyz,readyAt:t,sigma:q.sigma});
  }
  const modes={};
  for(const [k,points] of [['oracle',oracle],['stereo',stereo]])for(const [m,events] of [['three',contactCandidates(points)],['fit',scan(points,f.people)]]){
   modes[k+'_'+m]={...grade(events,f.knots),decision:conditional(events),events};
  }
  results.push({fps,name,offset,winner:f.winner,modes});
 }
 fs.writeFileSync(out,JSON.stringify({results,scoreEligible:false,limitations:['Known near-side service start, correct box and counterfactual legal contacts assumed for rule probe. No automatic server recognition or coverage certification.','Local fitted candidates and thresholds evaluated on the same synthetic development suite.']},null,2));
 for(const fps of [50,100])for(const k of Object.keys(results[0].modes)){
  const r=results.filter(q=>q.fps===fps);console.log(fps,k,JSON.stringify({found:r.reduce((s,q)=>s+q.modes[k].found,0),total:r.reduce((s,q)=>s+q.modes[k].total,0),falseCandidates:r.reduce((s,q)=>s+q.modes[k].falseCandidates,0),correct:r.filter(q=>q.modes[k].decision.winnerSide===q.winner).length,wrong:r.filter(q=>q.modes[k].decision.winnerSide!==null&&q.modes[k].decision.winnerSide!==q.winner).length,review:r.filter(q=>q.modes[k].decision.winnerSide===null).length}));
 }
}
if(require.main===module)main(process.argv[2]);
module.exports={fit,scan,conditional};
