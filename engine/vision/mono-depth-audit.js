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
