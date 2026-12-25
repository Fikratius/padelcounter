'use strict';
// Offline audit on released detections. Keep the target rays out of the
// trajectory fit and use them only to veto a mismatched trajectory. Never
// write depth into the measured stream or infer any contact/point here.
const {solve}=require('../../engine/vision/glass-ray-fit');
const {ray,valid}=require('../../engine/vision/ray-flight');
const {auditMonoDepth}=require('../../engine/vision/mono-depth-audit');

const distance=(a,b)=>Math.hypot(...a.map((x,j)=>x-b[j]));
const measured=p=>Number.isFinite(p.d)&&p.d>0&&p.rayEvidence?.length===2;
const inside=([x,y,z],side)=>x>.0325&&x<9.9675&&y>.0325&&y<19.9675&&
  (y-10)*side>.0325&&z>.0325&&z<7;
function miss(position,r){
  const v=position.map((x,j)=>x-r.origin[j]);
  const depth=v.reduce((a,x,j)=>a+x*r.direction[j],0);
  return depth>.05 ? distance(v,r.direction.map(x=>x*depth))/Math.max(.003,depth*r.angularSigma):Infinity;
}
function eligible(q,side){
  const rs=q.rayEvidence;
  return q.side===side&&Number.isFinite(q.t)&&Number.isFinite(q.readyAt)&&q.readyAt>=q.t&&
    rs?.length>=1&&rs.length<=2&&new Set(rs.map(r=>r?.camera)).size===rs.length&&
    rs.every(r=>valid(r)&&r.side===side&&r.provenance==='input_ray'&&!r.predicted&&
      r.observationId&&r.readyAt>=q.t&&r.readyAt<=q.readyAt);
}

// Fit a free flight from a tightly sampled neighbourhood. A gap between
// frames cannot be certified by a smooth fit, so only report positions at
// ticks with actual, compatible bearings. Short tails are labelled separately.
function recoverAt(ball,i){
  const p=ball[i], {t,side}=p;
  if(![-1,1].includes(side)||!eligible(p,side))return {status:'input'};
  let lo=i,hi=i;
  while(lo>0&&!ball[lo].breakBefore&&t-ball[lo-1].t<=.16+1e-8&&ball[lo].t-ball[lo-1].t<=.045&&
      eligible(ball[lo-1],side))lo--;
  while(hi+1<ball.length&&!ball[hi+1].breakBefore&&ball[hi+1].t-t<=.16+1e-8&&ball[hi+1].t-ball[hi].t<=.045&&
      eligible(ball[hi+1],side))hi++;
  const rows=ball.slice(lo,hi+1);
  const support=rows.filter(q=>q!==p);
  const anchors=support.filter(measured);
  if(anchors.length<5||anchors.at(-1).t-anchors[0].t<.08-1e-8)return {status:'anchors'};
  const gap=Math.min(...anchors.map(q=>Math.abs(q.t-t)));
  if(gap>.08+1e-8)return {status:'gap'};
  const ids=rows.flatMap(q=>q.rayEvidence.map(r=>r.observationId));
  if(new Set(ids).size!==ids.length||rows.some((q,j)=>j&&q.t<=rows[j-1].t))
    return {status:'duplicate'};
  if(rows.some(q=>q.rayEvidence.some(r=>r.capturedAt!==undefined&&
    (!Number.isFinite(r.capturedAt)||Math.abs(r.capturedAt-q.t)>.01||r.capturedAt>q.readyAt))))
    return {status:'clock'};
  const samples=support.flatMap(q=>q.rayEvidence.map(r=>({
    t:r.capturedAt??q.t,arc:0,r:ray(r)
  })));
  const fit=solve(samples,t,null,false);
  if(!fit||!(fit.sigma<=.2&&fit.chi<=3&&fit.peak<=4))return {status:'fit'};
  if(!fit.points.concat([fit.position]).every(x=>inside(x,side))||
     Math.hypot(...fit.velocity[0])>40)return {status:'geometry'};
  const error=Math.max(...p.rayEvidence.map(r=>{
    const dt=(r.capturedAt??t)-t;
    return miss(fit.position.map((x,j)=>x+dt*fit.velocity[0][j]-(j===2?4.905*dt*dt:0)),ray(r));
  }));
  if(!(error<=3))return {status:'bearing'};
  // Check the recovered range against a second model fitted only to the
  // triangulated depths. The two models share input and are not witnesses.
  const scale=q=>-Math.expm1(-.225*(q.t-t))/.225;
  const mean=f=>anchors.reduce((s,q)=>s+f(q),0)/anchors.length;
  const avgT=mean(scale),avgD=mean(q=>q.d);
  const slope=mean(q=>(scale(q)-avgT)*(q.d-avgD))/mean(q=>(scale(q)-avgT)**2);
  const range=avgD-avgT*slope;
  const delta=Math.abs(range-Math.abs(fit.position[1]-10));
  if(!(delta<.25&&Math.abs(slope)<40&&range>0&&range<=4.5&&Math.abs(fit.position[1]-10)<=4.5))return {status:'unstable'};
  const anchored=anchors[0].t<t&&anchors.at(-1).t>t;
  return {status:'supported',t,side,readyAt:Math.max(...rows.map(q=>q.readyAt)),
    xyz:fit.position,estimatedDepth:Math.abs(fit.position[1]-10),
    sigma:fit.sigma,chi:fit.chi,heldOutResidual:error,anchored,
    observedRayIds:p.rayEvidence.map(r=>r.observationId),
    supportRayIds:samples.map(q=>q.r.observationId),
    observed:false,confirmed:false,scoreEligible:false};
}

function stats(a){
  const sorted=a.slice().sort((x,y)=>x-y);
  return {n:a.length,mae:a.length?a.reduce((s,x)=>s+x,0)/a.length:null,
    p95:sorted[Math.ceil(a.length*.95)-1]??null,max:sorted.at(-1)??null};
}

// Test a fallback, never replace the linear estimate where it exists.
// Alternate retained cameras systematically. Also test the same target
// at the edge of the available prefix, without any future observations.
function validateDepth(ball){
  const errors=[],tails=[],sharedLinear=[],sharedModel=[];
  let tested=0,linearCount=0,tailTested=0;
  function mono(q,keep){
    const r=q.rayEvidence[keep],d=r.direction;
    return {t:q.t,readyAt:q.readyAt,side:q.side,breakBefore:q.breakBefore,d:null,z:null,
      h:Math.atan2(d[1],Math.abs(d[0])),v:Math.asin(d[2]),
      ids:[r.observationId],rayEvidence:[r]};
  }
  for(let i=0;i<ball.length;i++){
    const q=ball[i];
    if(!measured(q))continue;
    const clip=ball.slice(Math.max(0,i-20),i+21);
    const j=Math.min(i,20);
    const keep=i%2;
    clip[j]=mono(q,keep);
    tested++;
    const linear=auditMonoDepth(clip).estimates.find(p=>p.t===q.t);
    if(linear)linearCount++;
    const fit=recoverAt(clip,j);
    if(fit.status==='supported'){
      const error=Math.abs(fit.estimatedDepth-q.d);
      if(linear){
        sharedLinear.push(Math.abs(linear.estimatedDepth-q.d));
        sharedModel.push(error);
      }else errors.push(error);
    }
    // Keep the history and only one live ray at this tick. No future
    // support or stereo average can leak into this extrapolation test.
    tailTested++;
    const tail=recoverAt(clip.slice(0,j+1),j);
    if(tail.status==='supported')tails.push(Math.abs(tail.estimatedDepth-q.d));
  }
  return {reference:'withheld_stereo_proxy',tested,linearCount,
    additional:stats(errors),prefix:{tested:tailTested,...stats(tails)},
    overlap:{linear:stats(sharedLinear),ballistic:stats(sharedModel)}};
}

function auditTrajectoryGaps(input,{validate=false,recoveryFrames=[]}={}){
  // The observer omits ticks with competing detections. Use its raw
  // tick order to prevent an apparent 40 ms gap bridging that conflict.
  const order=new Map(recoveryFrames.map((f,i)=>[f.t,i]));
  const gaps=[];
  const ball=input.map((p,i)=>{
    if(!i)return p;
    const prev=input[i-1];
    if(p.t-prev.t>.18+1e-8)gaps.push({from:prev.t,to:p.t,seconds:p.t-prev.t});
    return order.size&&order.get(p.t)!==order.get(prev.t)+1?{...p,breakBefore:true}:p;
  });
  const estimates=[],rejected={},baseline=auditMonoDepth(ball);
  const existing=new Set(baseline.estimates.map(q=>q.t));
  let depth=0;
  for(let i=0;i<ball.length;i++){
    const q=ball[i];
    if(measured(q)){depth++;continue;}
    if(existing.has(q.t))continue;
    const result=recoverAt(ball,i);
    if(result.status==='supported')estimates.push(result);
    else rejected[result.status]=(rejected[result.status]??0)+1;
  }
  return {ticks:ball.length,measuredDepth:depth,linear:existing.size,gaps,
    additional:estimates.length,combined:existing.size+estimates.length,
    bracketed:estimates.filter(q=>q.anchored).length,rejected,estimates,
    ...(validate?{validation:validateDepth(ball)}:{}),scoreEligible:false};
}

module.exports={auditTrajectoryGaps,recoverAt};
