'use strict';
// Forward model for a SINGLE under-tape housing. A sparse optical model,
// not video from OV9281s. Truth, loss reasons and observed rays stay separate.
const {camerasForMount,profile}=require('../../engine/vision/observability');
const fx=640/Math.tan(55*Math.PI/180),fy=400;
const R=profile.ballDiameter/2;
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
const unit=v=>{const n=Math.hypot(...v);return v.map(x=>x/n);};
const local=p=>[p[1]-10,p[0]-5,p[2]??0];
const radial=(n,r)=>Array.from({length:n},(_,i)=>[r*Math.cos(i*2*Math.PI/n),r*Math.sin(i*2*Math.PI/n)]);
const disk=[[0,0],...radial(4,.48),...radial(8,.84)];
const pupil=[[0,0],...radial(4,.8)];
const defaults={mountSide:1,pitch:.047,wire:.0032,phaseY:0,phaseZ:0,pupilRadius:.0015,
 recess:.002,portRadius:.004,noisePx:.18,exposure:.0008,yawBias:0,k1:0,skew:0,
 vibration:0,drop:0,glare:false,clutter:0,burst:false,blind:null,delivery:.10,delayJitter:.01,
 bodyRadius:.25,contrast:1,seed:231,requireFour:false,playout:.35,minDiameter:4};
// Deterministic independent channel perturbations. No random state is
// consumed by a missing ball, so comparisons share the same noise.
function sample(seed,tick,i,n){
 let h=(seed+Math.imul(tick,374761393)+Math.imul(i+1,668265263)+Math.imul(n,1597334677))|0;
 h=Math.imul(h^(h>>>16),0x7feb352d);h=Math.imul(h^(h>>>15),0x846ca68b);
 return ((h^(h>>>16))>>>0)/4294967296;
}
function makeRig(options={}){
 const opt={...defaults,...options};
 if(![-1,1].includes(opt.mountSide)||!(opt.pitch>opt.wire&&opt.wire>0&&opt.portRadius>0&&
  opt.recess>=0&&opt.noisePx>=0&&opt.pupilRadius>=0&&opt.exposure>0&&opt.drop>=0&&opt.drop<=1&&
  opt.playout>=.1&&opt.playout<=.5&&opt.skew>=0&&opt.delivery>=0&&opt.delayJitter>=0&&
  opt.clutter>=0&&opt.clutter<=1&&opt.bodyRadius>=0&&opt.contrast>0&&opt.minDiameter>=2&&opt.minDiameter<=8))
  throw Error('invalid single-side rig');
 const cameras=camerasForMount(opt.mountSide,.015,.06).map(c=>({...c,mesh:c.side!==opt.mountSide}))
   .sort((a,b)=>Number(b.mesh)-Number(a.mesh));
 return {opt,cameras};
}
function bearing(c,u,v){
 const h=(u-640)/fx;
 return unit([c.f[0]+h*c.r[0],c.f[1]+h*c.r[1],(400-v)/fy]);
}
function occluded(o,v,people,ignore){
 const a=v[0]*v[0]+v[1]*v[1];
 if(a<1e-10)return false;
 for(const p of people){
  if(p===ignore)continue;
  const x=o[0]-p.x,y=o[1]-p.y,b=x*v[0]+y*v[1],det=b*b-a*(x*x+y*y-p.r*p.r);
  if(det<0)continue;
  const root=Math.sqrt(det),lo=Math.max(.001,(-b-root)/a),hi=Math.min(.999,(-b+root)/a);
  if(lo>hi)continue;
  const z=o[2]+lo*v[2],w=o[2]+hi*v[2];
  if(Math.max(z,w)>=0&&Math.min(z,w)<=p.h)return true;
 }
 return false;
}
function opening(c,v,o,opt,state){
 if(!c.mesh||v[0]===0)return 1;
 const f=-o[0]/v[0];
 if(f<=0||f>=1)return 1;
 let open=0;
 const wire=x=>Math.abs(x-Math.round(x/opt.pitch)*opt.pitch)<opt.wire/2;
 for(const [dy,dz] of pupil){
  const y=o[1]+v[1]*f+dy*opt.pupilRadius*(1-f);
  const z=o[2]+v[2]*f+dz*opt.pupilRadius*(1-f)-state.meshZ;
  if(Math.abs(y)>5||z>.88||z<0)open++;
  else if(z<.825&&!wire(y-opt.phaseY-state.meshY)&&!wire(z-opt.phaseZ))open++;
 }
 return open/pupil.length;
}
function projection(c,v,state,opt){
 const depth=dot(v,c.f),side=dot(v,c.r);
 if(depth<=.045)return null;
 const x=side/depth,y=v[2]/depth;
 const h=x+state.yaw*(1+x*x),z=y+state.pitch*(1+y*y);
 const lens=1+opt.k1*(h*h+z*z);
 return {u:640+fx*h*lens,v:400-fy*z*lens,d:depth,angle:Math.hypot(h,z)};
}
const inImage=q=>q&&q.u>=0&&q.u<1280&&q.v>=0&&q.v<800;
function channel(c,i,t,tick,opt){
 const rnd=n=>sample(opt.seed,tick,i,n);
 const shake=opt.vibration*Math.sin(2*Math.PI*7*t);
 const skew=opt.skew*(2*rnd(2)-1);
 const readyAt=t+Math.max(0,opt.delivery+skew+opt.delayJitter*(2*rnd(1)-1));
 const loss=opt.blind===c.id||rnd(0)<opt.drop||(opt.burst&&(tick+17*i)%251<8);
 return {o:[c.o[0],c.o[1],c.o[2]+shake*.18],meshZ:shake*.52,meshY:shake*.36,
  yaw:shake*.4+(i%2?1:-1)*opt.yawBias,pitch:shake*.6,skew,readyAt,loss,rnd};
}
function blob(c,p,velocity,people,state,opt){
 const o=state.o;
 const center=sub(p,o).map((x,k)=>x+velocity[k]*state.skew);
 const q=projection(c,center,state,opt);
 if(!q||!inImage(q))return {reason:'fov'};
 const size=2*R*fy/q.d;
 if(size<opt.minDiameter)return {reason:'small'};
 const speed=dot(velocity,c.f);
 const blur=opt.exposure*Math.hypot(fx*(dot(velocity,c.r)-speed*dot(center,c.r)/q.d),fy*(velocity[2]-speed*center[2]/q.d))/q.d;
 let x=0,y=0,light=0,mesh=0,body=0,rim=0,edge=0;
 for(const [a,b] of disk){
  const v=[center[0]+R*a*c.r[0],center[1]+R*a*c.r[1],center[2]+R*b];
  const image=projection(c,v,state,opt);
  if(!inImage(image)){edge++;continue;}
  if(opt.recess*image.angle>opt.portRadius){rim++;continue;}
  const transmission=opening(c,v,o,opt,state);
  mesh+=1-transmission;
  if(!transmission)continue;
  if(occluded(o,v,people)){body+=transmission;continue;}
  light+=transmission;x+=image.u*transmission;y+=image.v*transmission;
 }
 const fraction=light/disk.length;
 if(fraction<.6){
  const reason=Object.entries({rim,mesh,body,edge}).sort((a,b)=>b[1]-a[1])[0][0];
  return {reason,fraction};
 }
 const glare=opt.glare&&q.u>360&&q.u<860&&q.v<365;
 const contrast=opt.contrast*fraction*size/(size+blur)*(glare?.22:1);
 if(contrast<.38)return {reason:glare?'glare':blur>size*.3?'smear':'contrast',fraction};
 const uncertainty=opt.noisePx*Math.max(1,4/size)/Math.sqrt(contrast);
 const jitter=uncertainty*Math.sqrt(3);
 const u=Math.round((x/light+jitter*(2*state.rnd(3)-1))*8)/8;
 const v=Math.round((y/light+jitter*(2*state.rnd(4)-1))*8)/8;
 if(!inImage({u,v}))return {reason:'edge'};
 return {reason:'visible',u,v,fraction,blur,sigma:Math.max(.0005,uncertainty/fy)};
}

// Anonymous player proposals. Project each obstacle's feet through actual
// visible channels, quantize in pixels, then intersect the nominal floor.
// No source track ID, side, appearance or court coordinates are passed on.
function feet(c,person,people,state,opt){
 if(state.loss)return null;
 const v=sub([person.x,person.y,0],state.o);
 const q=projection(c,v,state,opt);
 if(!inImage(q)||opt.recess*q.angle>opt.portRadius||opening(c,v,state.o,opt,state)<.6||
  occluded(state.o,v,people,person))return null;
 const u=Math.round(q.u),w=Math.round(q.v);
 if(w<=400||u>=1280||w>=800)return null;
 const ray=bearing(c,u,w),k=-c.o[2]/ray[2];
 const xy=[5+c.o[1]+ray[1]*k,10+c.o[0]+ray[0]*k];
 return xy[0]>=0&&xy[0]<=10&&xy[1]>=0&&xy[1]<=20?xy:null;
}
function createSensor(options={}){
 const {opt,cameras}=makeRig(options);
 let last=null,previousPeople=null,playerSample=null,old=[],seq=0;
 function step({t,tick,xyz=null,sourceReadyAt=t,peopleXY=null,peopleTime=t}){
  if(!Number.isFinite(t)||!Number.isFinite(sourceReadyAt)||!Number.isInteger(tick)||t<0||(last&&t<=last.t))throw Error('invalid rig clock');
  if(xyz&&(!Array.isArray(xyz)||xyz.length!==3||!xyz.every(Number.isFinite)))throw Error('invalid scene point');
  const p=xyz&&local(xyz);
  let velocity=[0,0,0],motionKnown=false;
  if(p&&last?.p&&t-last.t<=.055){
   const v=sub(p,last.p).map(x=>x/(t-last.t));
   if(Math.hypot(...v)<45){velocity=v;motionKnown=true;}
  }
  last={p,t};
  const valid=Array.isArray(peopleXY)&&peopleTime<=t+1e-8&&t-peopleTime<=.51;
  const people=valid?peopleXY.map(([x,y])=>({x:y-10,y:x-5,r:opt.bodyRadius,h:1.75})):[];
  const complete=people.length===4&&people.filter(q=>q.x<0).length===2;
  const states=cameras.map((c,i)=>channel(c,i,t,tick,opt));
  const diagnostics={},candidates=[],packets=[];
  const readyAt=t+opt.playout;
  for(const [i,c] of cameras.entries()){
   const state=states[i],available=Math.max(state.readyAt,sourceReadyAt);
   const disabled=state.loss||state.readyAt>readyAt;
   const hit=disabled?{reason:state.loss?'lost':'late'}:!p?{reason:'no_source'}:
    sourceReadyAt>readyAt?{reason:'late_source'}:!complete&&opt.requireFour?{reason:'unknown_blockers'}:
    blob(c,p,velocity,people,state,opt);
   diagnostics[c.id]=hit;
   const pts=hit.reason==='visible'?[[hit.u,hit.v,hit.sigma,available]]:[];
   if(!disabled&&state.rnd(5)<opt.clutter)pts.push([state.rnd(6)*1280,state.rnd(7)*800,.0008,state.readyAt]);
   if(state.rnd(8)>.5)pts.reverse();
   packets.push({camera:c.id,t:t+state.skew,readyAt:state.readyAt,delivered:!disabled});
   for(const [index,[u,v,sigma,at]] of pts.entries())candidates.push({camera:c.id,side:c.side,
    origin:c.o.slice(),direction:bearing(c,u,v),angularSigma:sigma,readyAt:at,
    observationId:tick+'/'+c.id+'/'+index,provenance:'input_ray'});
  }
  if(!valid)playerSample=null;
  else if(previousPeople!==peopleTime){
   previousPeople=peopleTime;
   const measured=[];
   for(const [i,c] of cameras.entries()){
    if(states[i].readyAt>readyAt)continue;
    for(const a of people){
     const xy=feet(c,a,people,states[i],opt);
     if(!xy||measured.some(q=>Math.hypot(q[0]-xy[0],q[1]-xy[1])<.45))continue;
     measured.push(xy);
    }
   }
   const taken=new Set();
   const players=measured.map(xy=>{
    const side=xy[1]<10?-1:1;
    const matches=old.filter(q=>q.side===side&&!taken.has(q.trackletId)&&t-q.t<=.6)
     .map(q=>({q,d:Math.hypot(xy[0]-q.xy[0],xy[1]-q.xy[1])})).sort((a,b)=>a.d-b.d);
    const link=matches[0]?.d<.35+4*(t-matches[0]?.q.t)&&(!matches[1]||matches[1].d-matches[0].d>.25);
    const trackletId=link?matches[0].q.trackletId:'rig-'+(++seq);
    taken.add(trackletId);
    return {xy,side,trackletId,observed:true};
   });
   old=players.map(q=>({...q,t}));
   playerSample={t,readyAt:Math.max(t,...states.filter(s=>!s.loss&&s.readyAt<=readyAt).map(s=>s.readyAt)),players};
  }
  return {frame:{t,readyAt,candidates,players:playerSample},packets,diagnostics,complete,motionKnown};
 }
 return {step,cameras,opt};
}
module.exports={makeRig,createSensor,opening,blob,channel,bearing,local};
