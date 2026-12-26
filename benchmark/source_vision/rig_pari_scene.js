'use strict';
// Offline monocular scene builder. The end camera is used here only.
// No points, scoreboard, audio, player identities or inferred events are exported.
const fs=require('node:fs');
const {trackPixels}=require('../../engine/vision/end-court');
const {C,ray}=require('./rig_pari_camera');
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
const dist=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
const clamp=(v,l,h)=>Math.min(h,Math.max(l,v));
function pixel(p){
 const d=ray([p.x,p.y]);
 const sx=-d[0]/d[1],sz=-d[2]/d[1];
 // Distance along the court, limited by floor, side glass and end wall.
 const wall=sx<0?(.033-C[0])/sx:(9.967-C[0])/sx;
 const floor=sz<0?(.033-C[2])/sz:Infinity;
 return {...p,sx,sz,wall,floor,limit:Math.min(wall,floor,C[1]-.033)};
}
function at(p,d){
 d=clamp(d,.05,p.limit);
 return [C[0]+p.sx*d,20-C[1]+d,C[2]+p.sz*d];
}
function depth(p,z){return p.sz<-.01?clamp((z-C[2])/p.sz,.1,p.limit):p.limit;}

// Split fast flights at local velocity discontinuities. For the unobserved
// scale use a weak height model, then improve longitudinal velocity by
// minimising the horizontal and gravity-corrected vertical residuals.
// Do not fill missing times or fabricate samples between segments.
function segment(tr){
 const a=tr[0],b=tr.at(-1),dt=b.t-a.t;
 if(tr.length<4||dt<.095||dist(a,b)<35||Math.abs(b.y-a.y)<25)return [];
 const down=a.y<b.y;
 const start=down?a:b,stop=down?b:a;
 const maxY=stop.y;
 let h0=start.y<70?1.9:1.13;
 if(start.y<30)h0=2.8;
 const d0=depth(start,h0),d1=depth(stop,down&&maxY>145&&maxY<360?.12:.87);
 const prior=down?[d0,d1]:[d1,d0];
 let aa=0,ab=0,bb=0,ax=0,bx=0;
 function add(u,v,y,w){aa+=w*u*u;bb+=w*v*v;ab+=w*u*v;ax+=w*u*y;bx+=w*v*y;}
 add(1,0,prior[0],1);add(0,1,prior[1],1);
 for(const p of tr){
  const u=(p.t-a.t)/dt;
  for(const key of ['sx','sz']){
   add((1-u)*(p[key]-a[key]),u*(p[key]-b[key]),key==='sz'?4.905*dt*dt*u*(1-u):0,30/tr.length);
  }
 }
 const det=aa*bb-ab*ab;
 let l=clamp((ax*bb-ab*bx)/det,.3,a.limit),r=clamp((bx*aa-ab*ax)/det,.3,b.limit);
 // Short arcs exiting at the top are very poorly constrained in depth.
 // Bound longitudinal speed before rejecting impossible 3D links below.
 if(r-l>30*dt)r=l+30*dt;
 if(l-r>30*dt)l=r+30*dt;
 return tr.map(p=>[p,at(p,l+(r-l)*(p.t-a.t)/dt)]);
}

// Native resolution measurements of steep arcs which leave the top of
// the source image. Track past a reversal, including the outgoing samples.
function highArcs(rear){
 const rows=rear.map(([t,cs])=>cs.filter(([x,y,d,n])=>n<80&&d>=44)
  .map(([x,y,d])=>({x:x*.5,y:y*.5,t,contrast:d})));
 const out=[];
 for(const [i,row] of rows.entries())for(const first of row){
  if(first.y>12||first.contrast<55)continue;
  const tr=[first];
  for(let j=i+1;j<rows.length&&j<i+35;j++){
   const p=tr.at(-1),q=tr.at(-2);
   const dt=(rear[j][0]-p.t)*30;
   if(dt>2.5)break;
   const vx=q?(p.x-q.x)/(p.t-q.t)/30:0,vy=q?(p.y-q.y)/(p.t-q.t)/30:6;
   const score=c=>Math.hypot((c.x-p.x)/dt-vx,(c.y-p.y)/dt-vy);
   const cand=rows[j].filter(c=>Math.abs(c.x-p.x)<8*dt&&Math.abs(c.y-p.y)<13*dt&&
    (tr.length>6||c.y-p.y>1.5*dt)).sort((a,b)=>score(a)-score(b));
   if(cand.length&&score(cand[0])<(tr.length>=6?14:5.8))tr.push(cand[0]);
  }
  if(tr.length<9||tr[6].y-tr[0].y<20||mean(tr.slice(0,7).map(p=>p.contrast))<65)continue;
  out.push(tr.map(pixel));
 }
 return out;
}

// Fit two separate bounce times, rather than baking in a contact order.
// Search both sides of the floor turn. Ground and back glass give metric
// constraints. The retained positions always project onto measured rays.
function cornerRange(tr,k){
 const t0=tr[k].t;
 const samples=tr.slice(Math.max(0,k-8),k+9);
 let best=null;
 for(let j=-10;j<=10;j++)for(let m=-3;m<=5;m++)for(let speed=4;speed<=12;speed++){
  const wall=t0+j*.008,floor=t0+m*.005;
  const range=t=>C[1]-.033+speed*(t-wall)*(t<wall?1:-.72);
  const positions=samples.map(p=>{
   const d=range(p.t),u=p.t-floor;
   return {t:p.t-t0,x:C[0]+p.sx*d,h:C[2]+p.sz*d-.033+4.905*u*u,v:u*(u<0?-1:.68)};
  });
  const sum=f=>positions.reduce((s,p)=>s+f(p),0);
  const vz=sum(p=>p.v*p.h)/sum(p=>p.v*p.v);
  if(!(vz>3&&vz<20))continue;
  const xm=sum(p=>p.x)/positions.length,tm=sum(p=>p.t)/positions.length;
  const vx=sum(p=>(p.x-xm)*(p.t-tm))/sum(p=>(p.t-tm)**2);
  const loss=res=>Math.hypot(1,res)-1;
  const cost=sum(p=>loss((p.x-xm-vx*(p.t-tm))/.025)+loss((p.h-p.v*vz)/.04))+
   ((speed-7)/3)**2+((vz-10)/4)**2;
  if(!best||cost<best.cost)best={range,cost};
 }
 return best?.range;
}
function rebound(tr){
 // Infer the scale at a resolved change in image velocity by intersecting
 // its ray with the closest court boundary. Last 3D coordinate still
 // depends on the single-view surface assumption, especially near corners.
 let peak=0,k=0;
 for(let i=5;i<tr.length-2;i++){
  const p=tr[i],a=tr[i-2],b=tr[i+2];
  const vx=(p.x-a.x)/(p.t-a.t),vy=(p.y-a.y)/(p.t-a.t);
  const wx=(b.x-p.x)/(b.t-p.t),wy=(b.y-p.y)/(b.t-p.t);
  if(vy<55||!(wy<0||vx*wx<0&&Math.abs(vx-wx)>80))continue;
  const s=Math.hypot(vx-wx,vy-wy);
  if(s>peak){peak=s;k=i;}
  if(s>95&&vx*wx<0&&Math.abs(vx-wx)>80&&wy>0&&p.wall<p.floor){
   // Locate the actual lateral extremum before a later bounce.
   k=tr.slice(i-1,i+3).reduce((j,q)=>q.wall<tr[j].wall?tr.indexOf(q):j,i);
   break;
  }
 }
 if(!k||peak<95)return [];
 const h=tr[k];
 // At a deep vertical rebound fit the depth from both branches.
 const corner=h.limit>C[1]-1&&tr[k+2].y<h.y?cornerRange(tr,k):null;
 return tr.slice(0,k+10).map(p=>{
  const dt=p.t-h.t;
  return [p,at(p,corner?corner(p.t):h.limit+(dt<0?8:5)*dt)];
 });
}
function rejectJumps(rows){
 let last=null;
 return rows.map(([t,p])=>{
  if(!p)return [t,null];
  if(last&&t-last.t<.15&&Math.hypot(...p.map((x,j)=>x-last.p[j]))>45*(t-last.t))
   return [t,null];
  last={p,t};
  return [t,p];
 });
}
function reconstruct(data){
 const mask=JSON.stringify(data.mask);
 const plai=mask==='[0,0,0.35,0.28]'&&data.audioUsed===false&&data.overlayMasked===true&&
    !('audio' in data)&&!('audioPrefixes' in data);
 if(data.featureWidth!==960||(!plai&&mask!=='[0,0,0.301,0.235]')||
    data.schema!=='court-pixels-v1'||data.rear.length!==data.rows.length)throw Error('wrong camera preset');
 const netY=data.netY??116;
 const byT=new Map();
 function put(samples,quality){
  for(const [p,xyz] of samples)if((byT.get(p.t)?.quality??0)<quality&&xyz[2]<8)
   byT.set(p.t,{xyz,quality});
 }
 for(const src of trackPixels(data.rows)){
  const tr=src.map(pixel);
  const u=mean(tr.map(p=>p.cb)),contrast=mean(tr.map(p=>p.contrast));
  if(u>123||contrast<63||tr.length/(1+30*(tr.at(-1).t-tr[0].t))<.5)continue;
  const quality=contrast/10+(126-u)*.3;
  // Recover complete approaches and departures, including a slow descent near the tape.
  for(let i=0;i<tr.length-3;i++){
   let best=null;
   for(let j=i+3;j<tr.length;j++){
    const a=tr[i],b=tr[j],dt=b.t-a.t;
    if(dt>.76)break;
    if(Math.abs(b.y-a.y)<54||Math.abs(b.y-a.y)<165*dt)continue;
    const sub=tr.slice(i,j+1),path=sub.slice(1).reduce((s,q,n)=>s+dist(sub[n],q),0);
    if(dist(a,b)<.92*path||mean(sub.map(p=>p.cb))>121)continue;
    best=sub;
   }
   if(!best)continue;
   put(segment(best),quality);
   i+=best.length-2;
  }
  // Motion which is low in the image and has a vertical turn inside
  // a calibrated area of the floor. Anchor upward flight at that turn.
  for(let i=0;i<tr.length-6;i++){
   const p=tr[i],suffix=tr.slice(i).filter(q=>q.t-p.t<=.7);
   if(p.y<145||p.y>375||suffix.length<7||p.y-suffix[4].y<4||p.y-suffix[4].y>28||
    suffix.at(-1).y<p.y+6||Math.abs(suffix.at(-1).x-p.x)<30||u>117)continue;
   const before=data.rows.filter(([t])=>t<p.t&&t>p.t-.14).reverse();
   const pre=[];
   for(const [t,,,cs] of before){
    const last=pre.at(-1)??p;
    const q=cs.find(([x,y,n,u,k])=>k>60&&u<=126&&n<=65&&Math.abs(x-last.x)<15&&y<last.y-2&&y>last.y-26);
    if(q)pre.push(pixel({x:q[0],y:q[1],t}));
   }
   if(pre.length<2)continue;
   const end=suffix.at(-1),velocity=(depth(end,.9)-p.limit)/(end.t-p.t);
   for(const a of [...pre,...suffix])put([[a,at(a,p.limit+velocity*(a.t-p.t))]],35);
   break;
  }
  for(let i=5;i<tr.length-5;i++){
   const p=tr[i],prev=tr[i-5],tail=tr.slice(i).filter(q=>q.t-p.t<=.4);
   if(p.y<netY-8||p.y>netY+11||prev.y-p.y<17||tail.length<7||tail.some(a=>Math.abs(a.x-p.x)>15)||
      Math.max(...tail.map(a=>a.y))<netY+24||Math.min(...tail.map(a=>a.y))<p.y-2)continue;
   const approach=tr.slice(0,i+1).filter(q=>q.t>=p.t-.44);
   const a=approach[0],edge=C[1]-10-.04,rate=(edge-depth(a,.9))/(p.t-a.t);
   if(rate<4||rate>27)continue;
   for(const q of [...approach,...tail])put([[q,at(q,edge+(q.t-p.t)*(q.t<p.t?rate:-.75))]],40);
   break;
  }
 }
 for(const tr of highArcs(data.rear))put(rebound(tr),50);
 return rejectJumps(data.rows.map(([t])=>[t,byT.get(t)?.xyz??null]));
}
module.exports={reconstruct,highArcs,rebound,rejectJumps};
if(require.main===module){
 const input=JSON.parse(fs.readFileSync(process.argv[2]));
 const positions=reconstruct(input);
 fs.writeFileSync(process.argv[3],JSON.stringify({start:input.start,end:input.end,positions}));
 console.log(positions.filter(p=>p[1]).length,'monocular position hypotheses');
}
