'use strict';
// Research only. Measured spatial arcs and optional independently observed
// audio. A candidate is never a certified physical contact or point award.
const R=.0325,G=9.81;
const norm=a=>Math.hypot(...a);
const surfaces=[
 {id:'back0',axis:1,bound:R,sign:1},{id:'back20',axis:1,bound:20-R,sign:-1},
 {id:'side0',axis:0,bound:R,sign:1},{id:'side10',axis:0,bound:10-R,sign:-1}
];
function fit(rows,ref){
 if(rows.length<5||rows.some((r,i)=>r.observed!==true||!Number.isFinite(r.t)||!Array.isArray(r.xyz)||r.xyz.length!==3||!r.xyz.every(Number.isFinite)||!Number.isFinite(r.sigma)||r.sigma<=0||r.sigma>.15||(i&&r.t<=rows[i-1].t)))return null;
 const t=rows.map(r=>r.t-ref),w=rows.map(r=>1/r.sigma**2),S=w.reduce((a,b)=>a+b),m=t.reduce((a,b,i)=>a+b*w[i],0)/S,D=t.reduce((a,b,i)=>a+w[i]*(b-m)**2,0);
 if(D<=0||t.at(-1)-t[0]<.03||t.some((x,i)=>i&&x-t[i-1]>.05))return null;
 const y=rows.map((r,i)=>r.xyz.map((x,j)=>x+(j===2?.5*G*t[i]**2:0)));
 const mean=[0,1,2].map(j=>y.reduce((a,b,i)=>a+w[i]*b[j],0)/S);
 const v=mean.map((a,j)=>y.reduce((s,b,i)=>s+w[i]*(t[i]-m)*(b[j]-a),0)/D);
 const p=mean.map((a,j)=>a-m*v[j]);
 const chi=y.reduce((s,b,i)=>s+w[i]*norm(b.map((a,j)=>a-p[j]-t[i]*v[j]))**2,0)/Math.max(1,3*rows.length-6);
 if(!Number.isFinite(chi)||chi>3)return null;
 const scale=Math.max(1,chi);
 return {at:t=>p.map((x,j)=>x+v[j]*t-(j===2?.5*G*t*t:0)),vel:t=>v.map((x,j)=>x-(j===2?G*t:0)),sigma:t=>Math.sqrt(scale*(1/S+(t-m)**2/D)),chi};
}
function glassZone(p,s){
 const [x,y,z]=p;
 if(x<-.08||x>10.08||y<-.08||y>20.08||z<R||z>3)return false;
 return s.axis===1||y<=4||y>=16; // nominal original geometry, not surveyed
}
function bridge(pre,post,{maxGap=.24,maxSigma=.18,maxDistance=.18}={}){
 if(!pre.length||!post.length)return null;
 const lo=pre.at(-1).t,hi=post[0].t,gap=hi-lo;
 if(!(gap>0&&gap<=maxGap+1e-8))return null;
 const mid=(lo+hi)/2,A=fit(pre,mid),B=fit(post,mid);if(!A||!B)return null;
 const candidates=[];
 for(const s of surfaces){
  // Horizontal ballistic component is linear; independent arcs must each
  // intersect the SAME nominal glass plane inside the missing interval.
  const a=A.vel(0)[s.axis],b=B.vel(0)[s.axis];
  if(a*s.sign>=-2||b*s.sign<=.5||-b/a<.15||-b/a>1.05)continue;
  const ta=(s.bound-A.at(0)[s.axis])/a,tb=(s.bound-B.at(0)[s.axis])/b;
  if(ta<lo-mid||ta>hi-mid||tb<lo-mid||tb>hi-mid)continue;
  const tau=(ta+tb)/2,pa=A.at(tau),pb=B.at(tau),p=pa.map((x,i)=>(x+pb[i])/2),dist=norm(pa.map((x,i)=>x-pb[i]));
  const sigma=Math.hypot(A.sigma(tau),B.sigma(tau));
  if(!glassZone(p,s)||sigma>maxSigma||dist>maxDistance||Math.abs(ta-tb)>.035||norm(A.vel(tau))>45||norm(B.vel(tau))>45)continue;
  // Do not infer identity merely from a reversal; candidate association
  // across multiple tracklet pairs must also be resolved by caller.
  p[s.axis]=s.bound;
  candidates.push({kind:'glass',surface:s.id,t:mid+tau,xyz:p,arcGap:dist,sigma,clockSpan:[lo,hi],timeSigma:Math.hypot(A.sigma(tau)/Math.abs(a),B.sigma(tau)/Math.abs(b))/2,confirmed:false,identityCertified:false});
 }
 return candidates.length===1?candidates[0]:null;
}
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
module.exports={bridge,audioFeatures,associateAudio};
