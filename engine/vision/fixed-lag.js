'use strict';
// Delayed fixed-lag ray refit, separate from the causal IMM output.
// Reuse each measured ray once; no filtered state is used as another observation.
const {ray,valid}=require('./ray-flight');
const {triangulate}=require('./tracker');
const {solve,physical,walls}=require('./glass-ray-fit');
const R=.0325,G=9.81;
const norm=a=>Math.hypot(...a),dist=(a,b)=>norm(a.map((x,i)=>x-b[i]));
const surfaces=[...walls.map(w=>({...w,kind:'glass'})),{id:'floor',axis:2,p:R,kind:'floor',sign:1},{id:'net_positive',axis:1,p:10+R,kind:'net',sign:1},{id:'net_negative',axis:1,p:10-R,kind:'net',sign:-1}];
// A returning pair may be individually weak in depth. Require genuine
// calibrated primary rays and plausible pair geometry, then jointly fit
// the whole window. This does not turn weak pairs into stereo fixes.
function strong(f){
 const rs=f.rayEvidence;if(rs.length!==2||rs[0].side!==rs[1].side||!rs[0].side||rs.some(r=>!valid(r)||r.predicted||r.provenance==='prediction'||r.provenance==='temporal_pixel_supported')||dist(rs[0].origin,rs[1].origin)<.05)return false;
 const q=triangulate(rs,{minAngle:.003,maxGap:.08,maxSigma:3});
 return !!q&&Math.sign(q.position[0])===rs[0].side;
}
function point(f,t,at,kink){const d=t-at,v=f.velocity[kink&&d>0?1:0];return f.position.map((x,j)=>x+v[j]*d-(j===2?G*d*d/2:0));}
function admissible(f){return f&&f.chi<=3&&f.peak<=5&&f.velocity.every(v=>norm(v)<=45)&&f.points.every(([x,y,z])=>x>=-.04&&x<=10.04&&y>=-.04&&y<=20.04&&z>=0&&z<=7);}
function impactOK(f,w){
 if(w.kind==='glass')return physical(f,w);
 const [a,b]=f.velocity,axis=w.axis,ratio=-b[axis]/a[axis];
 if(!(ratio>=.08&&ratio<=1.05))return false;
 if(w.kind==='floor')return a[2]<-1&&b[2]>.5&&Math.abs(a[0]-b[0])<=4&&Math.abs(a[1]-b[1])<=4;
 return a[1]*w.sign<-1&&b[1]*w.sign>.1&&f.position[2]>=R&&f.position[2]<=.88+R;
}
function fitWindow(window,from,to,{step=.005,maxSigma=.25,fullOcclusionShadow=false}={}){
 const samples=[],origins=new Map();let side=null;
 for(const f of window){
  if(f.rayEvidence.length>2||new Set(f.rayEvidence.map(r=>r.camera)).size!==f.rayEvidence.length)return {status:'ambiguous_rays'};
  for(const raw of f.rayEvidence){
   if(!valid(raw)||raw.predicted||raw.provenance==='prediction')return {status:'invalid_rays'};
   const r=ray(raw);if(!r.side||side!==null&&r.side!==side)return {status:'side_change'};side=r.side;
   const o=origins.get(r.camera);if(o&&dist(o,r.origin)>1e-6)return {status:'moving_camera'};origins.set(r.camera,r.origin);samples.push({t:f.t,r,arc:0});
  }
 }
 if(samples.length<16||origins.size!==2)return {status:'support'};
 const f0=solve(samples,(from+to)/2,null,false),candidates=[],generic=[];
 const penalty=4*Math.log(2*samples.length);
 if(admissible(f0))candidates.push({f:f0,t:(from+to)/2,kink:false,kind:'flight',score:f0.cost});
 const n=Math.ceil((to-from)/step);
 for(let i=0;i<=n;i++){
  const t=from+(to-from)*i/n,ss=samples.map(s=>({...s,arc:+(s.t>t)}));
  if(ss.filter(s=>s.arc===0).length<8||ss.filter(s=>s.arc===1).length<8)continue;
  const u=solve(ss,t);if(admissible(u))generic.push({f:u,t,score:u.cost+penalty+Math.log(2*samples.length)});
  for(const w of surfaces){
   const f=solve(ss,t,w);if(admissible(f)&&impactOK(f,w))candidates.push({f,t,kink:true,kind:w.kind,surface:w.id,score:f.cost+penalty});
  }
 }
 candidates.sort((a,b)=>a.score-b.score);const best=candidates[0];
 if(!best)return {status:'no_physical_fit'};
 if(best.kink&&f0&&f0.cost-best.f.cost<20)return {status:'free_competes'};
 if(generic.some(q=>q.score<best.score-8))return {status:'interior_competes'};
 const near=candidates.filter(q=>q.score<=best.score+6);
 if(near.some(q=>q.kind!==best.kind||q.surface!==best.surface||best.kink&&Math.abs(q.t-best.t)>.035))return {status:'model_ambiguous'};
 // Never assert a wall when a comparable unconstrained impulse well away
 // from its surface also explains the rays.
 if(best.kink&&generic.some(q=>q.score<=best.score+6&&dist(q.f.position,best.f.position)>.30))return {status:'interior_competes'};
 const readyAt=Math.max(...window.map(f=>Math.max(f.t,f.readyAt??f.t))),positions=[];
 for(const row of window.filter(f=>f.t>=from&&f.t<to)){
  if(!row.rayEvidence.length&&!fullOcclusionShadow)continue;
  const p=point(best.f,row.t,best.t,best.kink),sigma=Math.max(...near.map(q=>q.f.positionSigma(row.t,+(q.kink&&row.t>q.t))+dist(p,point(q.f,row.t,q.t,q.kink))));
  if(sigma>maxSigma||!Number.isFinite(sigma))continue;
  positions.push({t:row.t,xyz:p,sigma,readyAt,observed:false,confirmed:false,identityCertified:false,scoreEligible:false,source:'fixed_lag_ray_refit'});
 }
 const timeInterval=[Math.min(...near.map(q=>q.t)),Math.max(...near.map(q=>q.t))];
 const contact=best.kink&&positions.length&&best.f.sigma<=maxSigma?{kind:best.kind,surface:best.surface,t:best.t,xyz:best.f.position,sigma:best.f.sigma,timeInterval,readyAt,confirmed:false,identityCertified:false,scoreEligible:false}:null;
 return {status:positions.length?'refined':'uncertain',positions,contact,model:best.kind,readyAt};
}
function smoothFixedLag(frames,{lag=.5,anchorCount=3,minMono=.08,step=.005,maxSigma=.25,fullOcclusionShadow=false}={}){
 if(![lag,minMono,step,maxSigma].every(Number.isFinite)||lag<.2||lag>.5||!Number.isInteger(anchorCount)||anchorCount<2||anchorCount>5||step<.003||minMono<.04||maxSigma<=0)throw Error('invalid fixed-lag configuration');
 if(!Array.isArray(frames)||frames.some((f,i)=>!Number.isFinite(f.t)||(i&&f.t<=frames[i-1].t)||!Array.isArray(f.rayEvidence)))throw Error('invalid smoother timeline');
 const positions=[],contacts=[],windows=[],status={};let loss=null,streak=0;
 const mark=(s)=>status[s]=(status[s]??0)+1;
 for(let i=0;i<frames.length;i++){
  const f=frames[i],stereo=strong(f);
  if(!stereo){
   if(streak>=anchorCount)loss={start:i,left:i-anchorCount,mono:0,returnAt:null};
   else if(loss&&loss.returnAt!==null)loss=null;
   streak=0;if(loss&&f.rayEvidence.length===1)loss.mono++;
   continue;
  }
  streak++;
  if(!loss)continue;
  if(loss.returnAt===null)loss.returnAt=i;
  if(streak<anchorCount)continue;
  const {start,left,returnAt,mono}=loss;loss=null;
  const from=frames[start].t,to=frames[returnAt].t,window=frames.slice(left,i+1);
  if(f.t-frames[left].t>lag+1e-8||to-from<minMono||(!fullOcclusionShadow&&mono<5)){mark('window_limits');continue;}
  if(window.some((r,j)=>j&&r.t-window[j-1].t>.05+1e-8)){mark('clock_gap');continue;}
  // A prolonged complete disappearance cannot be bridged just because
  // a ball appears later; a reappearing object may not be the same ball.
  let seen=window[0].t,tooLong=false;
  for(const r of window)if(r.rayEvidence.length){if(r.t-seen>.12+1e-8)tooLong=true;seen=r.t;}
  if(tooLong&&!fullOcclusionShadow){mark('observation_gap');continue;}
  const available=Math.max(...window.map(r=>Math.max(r.t,r.readyAt??r.t)));
  if(!Number.isFinite(available)||available-frames[left].t>lag+1e-8){mark('availability_limit');continue;}
  const q=fitWindow(window,from,to,{step,maxSigma,fullOcclusionShadow});mark(q.status);
  windows.push({from,to,readyAt:q.readyAt??f.t,status:q.status,model:q.model??null});
  if(q.positions)positions.push(...q.positions);if(q.contact)contacts.push(q.contact);
 }
 return {positions,contacts,windows,status,confirmed:false,scoreEligible:false};
}
module.exports={smoothFixedLag,fitWindow};
