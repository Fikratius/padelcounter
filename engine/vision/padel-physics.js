'use strict';
// Experimental physical hypotheses. No spin is measured by this model.
// The nominal court and material coefficients are not independently surveyed.
const {predict}=require('./ray-flight');
const {surfaceKinds}=require('./court-surface');
const R=.0325,G=9.81,M=.057,rho=1.2,A=Math.PI*R*R;
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=x=>Math.hypot(...x);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
function acceleration(v,w=[0,0,0]){
 const speed=norm(v),m=cross(w,v),n=norm(m);
 const drag=.5*rho*A*.55/M*speed;
 // C_L is a bounded engineering prior, not a measured aerodynamic curve.
 const lift=.5*rho*A/M*speed**2*Math.min(.25,1.1*R*n/Math.max(speed**2,1));
 return v.map((x,i)=>-drag*x+(n>1e-8?lift*m[i]/n:0)-(i===2?G:0));
}
function spinSeeds(v){
 const h=Math.hypot(v[0],v[1]),w=h>.1?[-v[1]/h*105,v[0]/h*105,0]:[105,0,0];
 return [{spinMode:'flat',spin:[0,0,0],penalty:0},{spinMode:'top',spin:w,penalty:.45},{spinMode:'back',spin:w.map(x=>-x),penalty:.45},{spinMode:'side+',spin:[0,0,105],penalty:.6},{spinMode:'side-',spin:[0,0,-105],penalty:.6}];
}
function advance(s,dt,noise){
 const a=acceleration(s.x.slice(3),s.spin),q=predict(s,dt,Math.hypot(noise,2));
 for(let j=0;j<3;j++){const d=a[j]+(j===2?G:0);q.x[j]+=.5*d*dt*dt;q.x[j+3]+=d*dt;}
 q.spin=(s.spin??[0,0,0]).map(x=>x*Math.exp(-dt*.3));
 return q;
}
function root(p,v,a,b,dt){
 if(Math.abs(a)<1e-9)return Math.abs(v)>1e-9?[(b-p)/v].filter(t=>t>1e-6&&t<=dt+1e-9):[];
 const d=v*v-2*a*(p-b);return d<0?[]:[(-v-Math.sqrt(d))/a,(-v+Math.sqrt(d))/a].filter(t=>t>1e-6&&t<=dt+1e-9).sort((a,b)=>a-b);
}
const surfaces=[[2,R,1,'floor'],[0,R,1,'boundary'],[0,10-R,-1,'boundary'],[1,R,1,'boundary'],[1,20-R,-1,'boundary']];
function impacts(s,dt,{variant='unknown',doors=[]}={}){
 const a=acceleration(s.x.slice(3),s.spin),out=[];
 for(const [axis,bound,sign,type] of surfaces.concat([[1,10,s.x[1]<10?-1:1,'net']])){
  for(const tau of root(s.x[axis],s.x[axis+3],a[axis],bound,dt)){
   if(sign*(s.x[axis+3]+tau*a[axis])>=-.3)continue;
   const p=s.x.slice(0,3).map((x,i)=>x+tau*s.x[i+3]+.5*tau*tau*a[i]);
   const outsideFloor=type==='floor'&&(p[0]<0||p[0]>10||p[1]<0||p[1]>20);
   if(outsideFloor&&!s.outside)continue;
   if(type==='net'&&(p[0]<0||p[0]>10||p[2]<R||p[2]>.88+R))continue;
   const wallBound=bound<1?0:axis===0?10:20;
   if(type==='boundary'&&doorClear(axis,wallBound,p,doors))continue;
   const kinds=type==='boundary'?surfaceKinds(axis,p,{variant}).filter(k=>['glass','fence'].includes(k)):[outsideFloor?'outside_ground':type];
   for(const kind of kinds)out.push({tau,axis,bound,sign,kind,id:axis+':'+bound,xyz:p});
  }
 }
 return out.sort((a,b)=>a.tau-b.tau);
}
function bounce(s,hit,e){
 const q={...s,x:s.x.slice(),P:s.P.map(r=>r.slice()),spin:(s.spin??[0,0,0]).slice()};
 const {axis,bound,sign,kind}=hit,n=[0,0,0];n[axis]=sign;
 const v=q.x.slice(3),vn=dot(v,n),normal=-(1+e)*vn;
 q.x[axis]=bound;
 const r=n.map(x=>-R*x),contact=cross(q.spin,r).map((x,i)=>x+v[i]);
 const slip=contact.map((x,i)=>x-dot(contact,n)*n[i]);
 const mu=['floor','outside_ground'].includes(kind)?.45:kind==='glass'?.20:kind==='fence'?.65:.40;
 const impulse=Math.min(mu*normal,norm(slip)/3.5);
 const dv=slip.map((x,i)=>normal*n[i]-(norm(slip)>1e-8?impulse*x/norm(slip):0));
 for(let j=0;j<3;j++)q.x[j+3]+=dv[j];
 const dw=cross(r,dv).map(x=>x/(.4*R*R));
 q.spin=q.spin.map((x,i)=>x+dw[i]);const w=norm(q.spin);if(w>420)q.spin=q.spin.map(x=>420*x/w);
 const scales=[1,1,1,1,1,1];scales[axis+3]=-e;
 q.P=q.P.map((row,i)=>row.map((x,j)=>x*scales[i]*scales[j]));
 for(let i=0;i<6;i++)q.P[i][i]+=i<3?.0025:kind==='fence'?12:4;
 return q;
}
const restitution={outside_ground:[.4,.65],floor:[.55,.75],glass:[.55,.75],fence:[.25,.55],net:[.12,.4]};
function envelope(p){return p[0]>=-3&&p[0]<=13&&p[1]>=-3&&p[1]<=23&&p[2]>=-.05&&p[2]<=9;}
function doorClear(axis,bound,p,doors=[]){
 if(axis!==0||!Array.isArray(doors))return false;
 return doors.some(d=>d?.surveyed===true&&d.axis===axis&&d.bound===bound&&
   Array.isArray(d.y)&&d.y.length===2&&d.y.every(Number.isFinite)&&
   Array.isArray(d.z)&&d.z.length===2&&d.z.every(Number.isFinite)&&
   p[1]>=d.y[0]+R&&p[1]<=d.y[1]-R&&p[2]>=d.z[0]+R&&p[2]<=d.z[1]-R);
}
function boundaryTransition(a,b,dt,t,{variant='unknown',doors=[],allowReentry=false}={}){
 const hits=[];
 for(const [axis,bound,sign] of [[0,0,-1],[0,10,1],[1,0,-1],[1,20,1]]){
  const u=(bound-a[axis])/(b[axis]-a[axis]);
  if(!Number.isFinite(u)||u<0||u>1)continue;
  const outward=(a[axis]-bound)*sign<=0&&(b[axis]-bound)*sign>0;
  const inward=allowReentry&&(a[axis]-bound)*sign>0&&(b[axis]-bound)*sign<=0;
  if(!outward&&!inward)continue;
  const p=a.slice(0,3).map((x,j)=>x+u*(b[j]-x)),k=surfaceKinds(axis,p,{variant});
  const route=doorClear(axis,bound,p,doors)?'door':k.length===1&&k[0]==='clearance'?axis===1?'end':'side':null;
  if(route)hits.push({kind:outward?'exit':'reentry',route,t:t-dt+u*dt,xyz:p,confirmed:false,scoreEligible:false});
 }
 return hits.length===1?hits[0]:null;
}
function boundaryCross(a,b,dt,t,opts={}){
 return boundaryTransition(a,b,dt,t,{...opts,allowReentry:false});
}
function append(s,event){
 return {...s,event,mode:event.kind,impactHistory:[...(s.impactHistory??[]).filter(e=>e.t>=event.t-.55),event].slice(-8)};
}
function branches(s,dt,t,noise,opts={}){
 const p=advance(s,dt,noise),out=[];
 const coast={...p,logWeight:s.logWeight-.015};
 const exit=boundaryTransition(s.x,p.x,dt,t,{...opts,allowReentry:!!s.outside});
 const inside=x=>x[0]>=-.08&&x[0]<=10.08&&x[1]>=-.08&&x[1]<=20.08;
 // Never silently treat passage through a solid wall as a legal exit.
 // Keep an unclassified exterior hypothesis only with known exterior
 // state or explicit clearance; uncertainty at the plane remains inside.
 if(exit)out.push({...append(coast,exit),outside:exit.kind==='exit'});
 else if(s.outside||inside(p.x))out.push(coast);
 const hs=impacts(s,dt,opts);
 // Preserve both near-simultaneous orderings. At most two impacts per
 // substep, and no contact at zero elapsed time is fabricated.
 for(const h of hs){
  if(s.event?.surfaceId===h.id&&t-dt+h.tau-s.event.t<.035)continue;
  for(const e of restitution[h.kind]){
   const at=bounce(advance(s,h.tau,noise),h,e),event={kind:h.kind,t:t-dt+h.tau,xyz:at.x.slice(0,3),surfaceId:h.id,confirmed:false,scoreEligible:false};
   const q=append(at,event),remaining=dt-h.tau;
   out.push({...advance(q,remaining,noise),logWeight:s.logWeight-2.2});
   const second=impacts(q,remaining,opts).filter(k=>k.id!==h.id&&k.tau>1e-5).slice(0,2);
   for(const k of second){
    const b=bounce(advance(q,k.tau,noise),k,restitution[k.kind][0]);
    const ev={kind:k.kind,t:event.t+k.tau,xyz:b.x.slice(0,3),surfaceId:k.id,confirmed:false,scoreEligible:false};
    out.push({...advance(append(b,ev),remaining-k.tau,noise),logWeight:s.logWeight-4.4});
   }
  }
 }
 const rk=opts.racketContext;
 if(rk?.observed===true&&Number.isFinite(rk.t)&&Math.abs(rk.t-t)<=.025&&Array.isArray(rk.xyz)&&rk.xyz.length===3&&rk.xyz.every(Number.isFinite)&&norm(rk.xyz.map((x,i)=>x-p.x[i]))<=.45&&(!s.event||t-s.event.t>=.09)){
  const q=append({...p,P:p.P.map(row=>row.slice())},{kind:'racket',t,xyz:p.x.slice(0,3),confirmed:false,scoreEligible:false});
  for(let i=3;i<6;i++)q.P[i][i]+=100;
  out.push({...q,logWeight:s.logWeight-3});
 }
 return out.filter(q=>envelope(q.x)&&norm(q.x.slice(3))<=45);
}
module.exports={acceleration,spinSeeds,advance,impacts,bounce,envelope,branches,boundaryCross,boundaryTransition,doorClear};
