'use strict';
// Offline shadow estimates only: never replace measured depth or referee evidence.
function auditMonoDepth(ball){
 const estimates=[];let left=null;
 for(let i=0;i<ball.length;i++){
  const b=ball[i];if(!(Number.isFinite(b.d)&&b.d>0))continue;
  if(left!==null){const a=ball[left],dt=b.t-a.t;
   if(a.side===b.side&&dt>0&&dt<=.18&&Math.abs(b.d-a.d)/dt<=35){
    const middle=ball.slice(left+1,i);
    if(middle.every(q=>q.side===a.side&&q.d==null&&q.ids?.length===1))for(const q of middle){
     const u=(q.t-a.t)/dt;if(!(u>0&&u<1))continue;
     const h=a.h+(b.h-a.h)*u,v=a.v+(b.v-a.v)*u;
     if(Math.hypot(q.h-h,q.v-v)>.03)continue;
     estimates.push({t:q.t,side:q.side,estimatedDepth:a.d+(b.d-a.d)*u,anchorTimes:[a.t,b.t],observedRayIds:q.ids,scoreEligible:false});
    }
   }
  }left=i;
 }
 return {estimated:estimates.length,estimates,scoreEligible:false};
}
module.exports={auditMonoDepth};

// Leave-one-out proxy validation. Stereo depth is a reference, not ground truth.
function validateMonoDepth(ball){
 const errors=[],bands=[[],[],[]];let eligible=0;
 for(let i=1;i<ball.length-1;i++){
  const a=ball[i-1],q=ball[i],b=ball[i+1];
  if(![a,q,b].every(p=>Number.isFinite(p.d)&&p.d>0&&p.side===q.side))continue;
  if(b.t-a.t>.18||!(a.t<q.t&&q.t<b.t))continue;
  eligible++;
  const masked={...q,d:null,ids:q.ids.slice(0,1)};
  const r=auditMonoDepth([a,masked,b]).estimates[0];if(!r)continue;
  const e=Math.abs(r.estimatedDepth-q.d);errors.push(e);bands[q.d<=4.5?0:q.d<=7?1:2].push(e);
 }
 const stats=xs=>({n:xs.length,mae:xs.length?xs.reduce((a,b)=>a+b,0)/xs.length:null,max:xs.length?Math.max(...xs):null});
 return {eligible,...stats(errors),bands:bands.map(stats),reference:'stereo_proxy',scoreEligible:false};
}
module.exports.validateMonoDepth=validateMonoDepth;

// Measure temporal coverage without inventing motion across gaps or sides.
function auditContinuity(ball,maxGap=.18){
 const runs=[];let run=null;
 for(const q of ball){
  if(!run||q.side!==run.side||q.t-run.end>maxGap||q.t<=run.end){run={side:q.side,start:q.t,end:q.t,n:0,depth:0};runs.push(run)}
  run.end=q.t;run.n++;if(Number.isFinite(q.d)&&q.d>0)run.depth++;
 }
 return {runs:runs.length,longestSeconds:runs.reduce((m,r)=>Math.max(m,r.end-r.start),0),supportedRuns:runs.filter(r=>r.depth>=5&&r.end-r.start>=.099).length,segments:runs,scoreEligible:false};
}
module.exports.auditContinuity=auditContinuity;
