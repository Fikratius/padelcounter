'use strict';
const norm=a=>Math.hypot(...a);
// Acoustic features for eventual supervised classifier: arbitrary classes
// cannot be inferred from these alone. Input PCM must already be aligned.
function audioFeatures(samples,hz){
 if(!Number.isFinite(hz)||hz<8000||samples.length<32||!Array.from(samples).every(Number.isFinite))return null;
 const N=samples.length,m=samples.reduce((a,b)=>a+b,0)/N,x=Array.from(samples,(v,i)=>(v-m)*(.5-.5*Math.cos(2*Math.PI*i/(N-1))));
 const rms=Math.sqrt(x.reduce((s,v)=>s+v*v,0)/N);
 if(rms<=1e-10)return {rms,centroid:0,bandFractions:[0,0,0],crest:0};
 let energy=0,weighted=0;const bands=[0,0,0];
 for(let k=1;k<=Math.floor(N/2);k++){
  let a=0,b=0;for(let i=0;i<N;i++){const ph=2*Math.PI*k*i/N;a+=x[i]*Math.cos(ph);b+=x[i]*Math.sin(ph);}
  const e=a*a+b*b,f=k*hz/N;energy+=e;weighted+=f*e;bands[f<500?0:f<2000?1:2]+=e;
 }
 return {rms,centroid:weighted/energy,bandFractions:bands.map(x=>x/energy),crest:Math.max(...x.map(Math.abs))/rms};
}
function associateAudio(contact,events,{micXYZ,clockSigma,soundSpeed=343}={}){
 if(!contact||!Array.isArray(micXYZ)||micXYZ.length!==3||!micXYZ.every(Number.isFinite)||!Number.isFinite(clockSigma)||clockSigma<0||!Number.isFinite(soundSpeed)||soundSpeed<=0)return null;
 const delay=norm(contact.xyz.map((x,i)=>x-micXYZ[i]))/soundSpeed,expected=contact.t+delay;
 const window=Math.max(.012,3*Math.hypot(contact.timeSigma,clockSigma,contact.sigma/soundSpeed));
 if(window>.08)return null; // excessive clock/geometry uncertainty
 const matches=events.filter(e=>e.observed===true&&Number.isFinite(e.t)&&Math.abs(e.t-expected)<=window);
 if(matches.length!==1)return null;
 return {expectedArrival:expected,arrival:matches[0].t,residual:matches[0].t-expected,window,features:matches[0].features??null,
 acousticCoincidence:true,glassClassVerified:false,confirmed:false};
}
// The glass fit's profile interval is a range of plausible times, not a
// standard deviation. Expand its boundaries by independent clock uncertainty.
function associateAudioInterval(contact,events,{micXYZ,clockSigma,soundSpeed=343,availableThrough}={}){
 if(!contact||!Array.isArray(contact.xyz)||!contact.xyz.every(Number.isFinite)||!Array.isArray(contact.timeInterval)||contact.timeInterval.length!==2||!contact.timeInterval.every(Number.isFinite)||contact.timeInterval[1]<contact.timeInterval[0]||!Number.isFinite(contact.sigma)||contact.sigma<=0||!Array.isArray(micXYZ)||micXYZ.length!==3||!micXYZ.every(Number.isFinite)||!Number.isFinite(clockSigma)||clockSigma<0||!Number.isFinite(soundSpeed)||soundSpeed<=0||!Number.isFinite(availableThrough))return null;
 const delay=norm(contact.xyz.map((x,i)=>x-micXYZ[i]))/soundSpeed;
 const pad=Math.max(.006,3*Math.hypot(clockSigma,contact.sigma/soundSpeed));
 const lo=contact.timeInterval[0]+delay-pad,hi=contact.timeInterval[1]+delay+pad;
 if(hi-lo>.16||availableThrough<hi)return null;
 const matches=events.filter(e=>e.observed===true&&Number.isFinite(e.t)&&e.t>=lo&&e.t<=hi&&Number.isFinite(e.readyAt)&&e.readyAt>=e.t&&e.readyAt<=availableThrough);
 if(matches.length!==1)return null;
 const e=matches[0];
 return {expectedArrival:contact.t+delay,arrival:e.t,arrivalInterval:[lo,hi],residual:e.t-contact.t-delay,readyAt:Math.max(hi,e.readyAt),features:e.features??null,acousticCoincidence:true,glassClassVerified:false,confirmed:false};
}
module.exports={audioFeatures,associateAudio,associateAudioInterval};
