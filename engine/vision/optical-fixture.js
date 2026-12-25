'use strict';
// Synthetic optical simulator for regression only. Never required by the judge.
const {camerasForMount,project,profile}=require('./observability');

function random(seed){
 let state=seed>>>0;
 return ()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296};
}

// Deliberately separate from both scoring implementations. Construct three
// completed sets including a tiebreak, advantage games and both end changes.
function schedule(){
 const games=['ABABABABAA','BAABABBABAAB','ABABABAAA'];
 const out=[];
 let near=0;
 for(let set=0;set<games.length;set++){
  const rally=(token)=>out.push({team:Number(token==='B'),near});
  for(const [j,w] of [...games[set]].entries()){
   const template=['WWWW','LWLLWWWW','WLLWWLWW','LWWLWW'][(set+j)%4];
   for(const x of template)rally(x==='W'?w:(w==='A'?'B':'A'));
   if(j%2===0)near=1-near;
  }
  if(set===1){
   const tie='ABABABABABABBB';
   for(const [i,x] of [...tie].entries()){rally(x);if((i+1)%6===0)near=1-near;}
   near=1-near;
  }
 }
 return out;
}
const dot=(a,b)=>a.reduce((s,x,j)=>s+x*b[j],0);
function pixels(rig,xyz,t,k,quantum){
 if(!xyz)return [];
 const fx=profile.width/2/Math.tan(profile.hfov*Math.PI/360),fy=profile.height/2;
 const rays=[];
 for(const c of rig){
  if(c.side!==Math.sign(xyz[1]-10))continue;
  const obs=project(c,xyz);
  if(!obs.qualified)continue;
  const d=dot(obs.vec,c.f);
  const measure=(u)=>quantum?Math.round(u/quantum)*quantum:u;
  const x=measure(dot(obs.vec,c.r)*fx/d)/fx, y=measure(obs.vec[2]*fy/d)/fy;
  rays.push({camera:c.id,side:c.side,origin:c.o.slice(),direction:c.f.map((v,j)=>v+c.r[j]*x+(j===2?y:0)),
   angularSigma:Math.max(.0001,quantum/Math.sqrt(12)/fy),observationId:k+'/'+c.id,readyAt:t+.01,provenance:'input_ray'});
 }
 return rays;
}
// The same four appearance descriptors move between halves. No explicit IDs,
// team field, or update command is supplied. Observations are shuffled.
function people(near,t,rng){
 const players=Array.from({length:4},(_,i)=>{
  const s=Number(i>=2)===near?-1:1;
  return {xy:[(i%2?7:3)+.2*Math.sin(t+i),10+s*(5+.3*Math.cos(t+i))],
   observed:true,side:s,appearance:[0,1,2,3].map(j=>Number(i===j)+.03*(rng()-.5))};
 });
 for(let i=3;i;i--){const j=Math.floor(rng()*(i+1));[players[i],players[j]]=[players[j],players[i]];}
 return {t,readyAt:t+.012,players};
}

// Final volley exchange followed by two impacts. A varying number of prior
// volleys, widths, speeds, flight times and coefficients of restitution.
function motion(side,rng){
 const r=.0325, legs=[],n=1+Math.floor(rng()*3);
 let a=[4.5+rng(),10+side*(n%2?-1:1)*(3.5+rng()),1.2+.3*rng()];
 let time=0;
 const add=(b,d)=>{
  const v=b.map((x,i)=>(x-a[i])/d+(i===2?4.905*d:0));
  legs.push({p:a,v,start:time,end:time+d});time+=d;a=b;
 };
 for(let i=0;i<n;i++)add([4.5+rng(),10-Math.sign(a[1]-10)*(3+rng()),1.25+.2*rng()],.63+.16*rng());
 add([4.6+.8*rng(),10-side*(2.05+.55*rng()),r],.72+.12*rng());
 const down=legs.at(-1),duration=.43+.13*rng(),retention=.70+.15*rng();
 const after=h=>[a[0]+down.v[0]*retention*h,a[1]+down.v[1]*retention*h,r];
 add(after(duration),duration);
 const terminal=time;
 add(after(duration*.6),duration*.6);
 return {terminal,at(u){
  const q=legs.find(l=>u>=l.start&&u<l.end);
  if(!q||u>=terminal+.14)return null;
  const d=u-q.start;
  return q.p.map((x,j)=>x+q.v[j]*d-(j===2?4.905*d*d:0));
 }};
}

function* frames({seed=77,quantum=.125,hz=50,limit=Infinity,mountSide=1,drop=0}={}, reference){
 const rig=camerasForMount(mountSide),rng=random(seed),appearance=random(seed+137),loss=random(seed+839);

 const fixture=schedule();
 let frame=0,previous=0;
 for(const {near,team} of fixture.slice(0,limit)){
  const flight=motion(near===team?-1:1,rng),switching=near!==previous;
  const start=frame/hz+(switching?3.6:1.6)+rng()*.48;
  const swapAt=frame/hz+(switching?1.3:0);
  reference?.({team,t:start+flight.terminal});previous=near;
  while(frame/hz<start+flight.terminal+.75){
   const t=frame/hz;
   const candidates=pixels(rig,flight.at(t-start),t,frame,quantum).filter(()=>loss()>=drop);
   const players=t>=swapAt&&frame%Math.round(hz/5)===0?people(near,t,appearance):undefined;
   const f={t,readyAt:t+.04,candidates,players};
   yield f;
   frame++;
  }
 }
}
module.exports={random,motion,pixels,schedule,frames};
