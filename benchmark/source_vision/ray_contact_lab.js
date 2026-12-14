'use strict';
// Joint position/velocity from original bearing measurements only.
// Conditional optical events; no verified witnesses or score awards.
const fs=require('node:fs');
const {solve}=require('../../engine/vision/glass-ray-fit');
const {ray}=require('../../engine/vision/ray-flight');
const {base,cameras,rays,stereo,suite,measure}=require('./optics_parameter_lab');
const {conditional}=require('./ideal_contact_fit_ab');
const norm=a=>Math.hypot(...a),sub=(a,b)=>a.map((v,i)=>v-b[i]),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const surfaces=[{kind:'ground_candidate',axis:2,p:.0325,sign:1},{kind:'net_candidate',axis:1,p:10-.0325,sign:-1},{kind:'net_candidate',axis:1,p:10+.0325,sign:1},{kind:'wall_or_fence_candidate',axis:1,p:.0325,sign:1},{kind:'wall_or_fence_candidate',axis:1,p:20-.0325,sign:-1},{kind:'wall_or_fence_candidate',axis:0,p:.0325,sign:1},{kind:'wall_or_fence_candidate',axis:0,p:10-.0325,sign:-1}];
function error(f,t,ss){
 if(!f||!ss.length)return Infinity;
 return Math.sqrt(ss.reduce((sum,s)=>{
  const d=s.t-t,p=f.position.map((x,j)=>x+d*f.velocity[s.arc][j]-(j===2?4.905*d*d:0)),q=sub(p,s.r.origin),z=dot(q,s.r.direction);
  return sum+(z<=.045?Infinity:(norm(q.map((x,i)=>x-z*s.r.direction[i]))/Math.max(.003,z*s.r.angularSigma))**2);
 },0)/ss.length);
}
function plausible(f,w,people,t){
 if(!f||f.sigma>.35||f.chi>3||f.peak>5||f.velocity.some(v=>norm(v)>45)||f.points.some(p=>p[0]<-.08||p[0]>10.08||p[1]<-.08||p[1]>20.08||p[2]<-.04||p[2]>8))return false;
 const p=f.position,[u,v]=f.velocity;
 if(!w)return p[2]>=.3&&p[2]<=3.5&&Math.abs(p[1]-10)>.18&&Math.min(p[0],10-p[0],p[1],20-p[1])>.25&&norm(sub(u,v))>=3&&people(t).players.some(q=>norm(sub(q.xy,p.slice(0,2)))<1.4);
 if(u[w.axis]*w.sign>=-1||v[w.axis]*w.sign<.15)return false;
 const ratio=-v[w.axis]/u[w.axis];
 if(ratio>1.2||ratio<.03)return false;
 if(w.kind==='net_candidate'&&(p[2]<.03||p[2]>.93))return false;
 if(w.kind==='wall_or_fence_candidate'&&(p[2]<.03||p[2]>3.9))return false;
 return true;
}
function scan(frames,people){
 const out=[],observed=frames.filter(f=>f.rs.length);
 for(let i=1;i<observed.length;i++){
  const a=observed[i-1].t,b=observed[i].t,gap=b-a;
  if(gap>.52)continue;
  const pre=observed.filter(f=>f.t>=a-.19&&f.t<=a),post=observed.filter(f=>f.t>=b&&f.t<=b+.19);
  if(pre.length<5||post.length<5||pre.at(-1).t-pre[0].t<.06||post.at(-1).t-post[0].t<.06)continue;
  // Do not assume events can only occur during stereo gaps.
  const ss=[pre,post].flatMap((rr,arc)=>rr.flatMap((f,j)=>f.rs.map(r=>({t:f.t,arc,r:ray(r),test:j%4===0}))));
  const tr=ss.filter(s=>!s.test),te=ss.filter(s=>s.test);
  const mid=(a+b)/2,free=solve(tr,mid,null,false),freeErr=error(free,mid,te);
  if(free&&free.chi<1.2&&freeErr<1.7)continue;
  let candidates=[];
  for(let n=0;n<=Math.max(1,Math.ceil(gap/.01));n++){
   const t=a+gap*n/Math.max(1,Math.ceil(gap/.01));
   const kink=solve(tr,t,null,true);
   const models=[...surfaces,null];
   for(const w of models){
    const f=w?solve(tr,t,w,true):kink;
    if(!plausible(f,w,people,t)||free&&free.cost-f.cost<18||w&&kink&&kink.cost<f.cost-12)continue;
    const held=error(f,t,te);
    if(held>4||freeErr<held*1.35)continue;
    candidates.push({kind:w?.kind??'possible_racket_candidate',surface:w?{axis:w.axis,p:w.p}:null,t,xyz:f.position,side:Math.sign(f.position[1]-10),sigma:f.sigma,trainChi:f.chi,testRms:held,cost:f.cost+(w?0:4),gap,confirmed:false,scoreEligible:false});
   }
  }
  candidates.sort((a,b)=>a.cost-b.cost);
  if(!candidates.length)continue;
  const p=candidates[0],ambiguous=candidates.some(q=>q.cost<=p.cost+4&&(q.kind!==p.kind||norm(sub(q.xyz,p.xyz))>.35));
  if(!ambiguous)out.push(p);
 }
 const keep=[];
 for(const p of out.sort((a,b)=>a.cost-b.cost))if(!keep.some(q=>Math.abs(p.t-q.t)<.13))keep.push(p);
 return keep.sort((a,b)=>a.t-b.t);
}
function monoFit(frames){
 const out=[],observed=frames.filter(f=>f.rs.length);
 for(let i=0;i<observed.length;i++){
  const f=observed[i];if(f.rs.length!==1)continue;
  const w=observed.filter(q=>q.t>=f.t-.42&&q.t<=f.t);
  if(w.length<12||f.t-w[0].t<.22||w.some((q,i)=>i&&q.t-w[i-1].t>.061))continue;
  const ss=w.flatMap((q,i)=>q.rs.map(r=>({t:q.t,arc:0,r:ray(r),test:i%4===0})));
  if(ss.some(s=>s.r.side!==f.rs[0].side))continue;
  const tr=ss.filter(s=>!s.test),te=ss.filter(s=>s.test),p=solve(tr,f.t,null,false),all=solve(ss,f.t,null,false);
  if(!p||!all||p.chi>2.5||all.sigma>.25||error(p,f.t,te)>3||norm(sub(p.position,all.position))>.15||norm(all.velocity[0])>45||all.points.some(p=>p[2]<-.03||p[0]<0||p[0]>10||p[1]<0||p[1]>20))continue;
  out.push({t:f.t,xyz:all.position,sigma:all.sigma,confirmed:false,modelAssisted:true,scoreEligible:false,originCount:new Set(ss.map(s=>s.r.camera)).size});
 }
 return out;
}
function grade(events,truth){
 const k={ground:'ground_candidate',net:'net_candidate',wall:'wall_or_fence_candidate',racket:'possible_racket_candidate'};
 const rows=truth.filter(q=>k[q.kind]).map(q=>({kind:q.kind,t:q.t,found:events.some(e=>e.kind===k[q.kind]&&Math.abs(e.t-q.t)<=.075&&norm(sub(e.xyz,q.p))<=.5)}));
 return {found:rows.filter(q=>q.found).length,total:rows.length,falseCandidates:events.filter(e=>!truth.some(q=>k[q.kind]===e.kind&&Math.abs(e.t-q.t)<=.075&&norm(sub(e.xyz,q.p))<=.5)).length,rows};
}
function run(cfg,fixtures){
 const cs=cameras(cfg),res=[];
 for(const f of fixtures){
  const frames=Array.from({length:Math.round(f.duration*50)+1},(_,i)=>{const t=i/50;return {t,rs:rays(cs,f.xyz(t),f.people(t).players,cfg)};});
  const events=scan(frames,f.people),mono=monoFit(frames),d=conditional(events);
  res.push({name:f.name,offset:f.offset,contacts:grade(events,f.knots),events,mono:{count:mono.length,correct:mono.filter(q=>norm(sub(q.xyz,f.xyz(q.t)))<=.25).length,singleOrigin:mono.filter(q=>q.originCount===1).length},decision:d,truthWinner:f.winner});
 }
 return {cfg,geometry:measure(cfg,fixtures),results:res,summary:{found:res.reduce((s,q)=>s+q.contacts.found,0),total:res.reduce((s,q)=>s+q.contacts.total,0),falseCandidates:res.reduce((s,q)=>s+q.contacts.falseCandidates,0),correct:res.filter(q=>q.decision.winnerSide===q.truthWinner).length,wrong:res.filter(q=>q.decision.winnerSide!==null&&q.decision.winnerSide!==q.truthWinner).length,mono:res.reduce((s,q)=>s+q.mono.count,0),monoCorrect:res.reduce((s,q)=>s+q.mono.correct,0),singleOrigin:res.reduce((s,q)=>s+q.mono.singleOrigin,0)}};
}
function main(sweep,out){
 const s=JSON.parse(fs.readFileSync(sweep)),variants={base,face:{...base,face:.045},fixed:s.fixed[0].cfg,nominal:s.nominal[0].cfg,relaxed:s.relaxed[0].cfg,top:s.top[0].cfg};
 const result={};
 for(const [name,cfg] of Object.entries(variants)){
  const r=run(cfg,suite([-.8,.8]));result[name]=r;console.log(name,JSON.stringify(r.summary));
 }
 fs.writeFileSync(out,JSON.stringify({result,scoreEligible:false,limitations:['Separate lateral offsets, same four generated scenario families.','Physical fits evaluated on synthetic projected rays, no real pixel/racket/serve verification.','Conditional rule result assumes known serve start, legal contacts and complete context; no actual point awarded.','Mono fits can be ill-conditioned; model uses gravity and held-out bearings, not direct depth measurements.']},null,2));
}
if(require.main===module)main(...process.argv.slice(2));
module.exports={scan,monoFit,run};
