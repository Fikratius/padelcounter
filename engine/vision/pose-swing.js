'use strict';
// Causal image-plane motion cue, not a measured racket contact.
// Normalize relative wrist displacement by projected torso length.
// Same camera and same local player track only; no cross-view ID inference.
function createPoseSwing({minSpeed=4,minSamples=3,maxGap=.085}={}){
 const by=new Map(),events=[];let last=-Infinity;
 function push({t,readyAt,samples=[]}){
  if(!Number.isFinite(t)||t<=last||!Number.isFinite(readyAt)||readyAt<t)throw Error('invalid pose clock');last=t;
  const fresh=[];
  for(const p of samples){
   if(p.observed!==true||typeof p.camera!=='string'||!p.camera||p.tracklet==null||p.t!==t||!Number.isFinite(p.readyAt)||p.readyAt<t||p.readyAt>readyAt||!Array.isArray(p.joints)||p.joints.length!==17)continue;
   const J=p.joints;
   if(J.some(q=>!Array.isArray(q)||q.length!==3||!q.every(Number.isFinite)))continue;
   const mid=(a,b)=>[(J[a][0]+J[b][0])/2,(J[a][1]+J[b][1])/2],h=mid(11,12),s=mid(5,6),scale=Math.hypot(s[0]-h[0],s[1]-h[1]);
   if(scale<6)continue;
   for(const wrist of [9,10]){
    if([5,6,11,12,wrist].some(k=>J[k][2]<.5))continue;
    const k=p.camera+'/'+p.tracklet+'/'+wrist,xy=J[wrist].slice(0,2).map((v,j)=>(v-h[j])/scale),old=by.get(k),dt=old?t-old.t:Infinity;
    const speed=dt>0&&dt<=maxGap?Math.hypot(...xy.map((v,j)=>v-old.xy[j]))/dt:0;
    const moving=speed>=minSpeed&&speed<=35,n=moving?(old?.n??0)+1:0,start=n===1?old.t:n?old.start:t;
    const active=n>=minSamples;
    by.set(k,{t,xy,n,start,active});
    if(active&&!old?.active){
     const e={kind:'pose_swing_candidate',t:start,end:t,readyAt,camera:p.camera,tracklet:p.tracklet,wrist,speed,confirmed:false,identityCertified:false,scoreEligible:false};
     events.push(e);fresh.push(e);
    }
   }
  }
  for(const [k,q] of by)if(t-q.t>.3)by.delete(k);
  return fresh;
 }
 return {push,report:()=>({events:events.slice(),confirmedContacts:0,scoreEligible:false})};
}
module.exports={createPoseSwing};
