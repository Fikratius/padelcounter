'use strict';
// Extra geometric evidence from a selected source track. It never certifies
// ball identity, contact legality or complete rally coverage.
function surfaceEvidence(provenance,{maxGap=.065,maxSep=.09,maxClockResidual=.012}={}){
 const out=[],good=q=>q?.source&&q.p?.xyz?.length===3&&q.p.xyz.every(Number.isFinite)&&q.source.sep<=maxSep&&Math.abs(q.source.clockResidual)<=maxClockResidual&&q.source.angle>=.03;
 const v=(a,b)=>a.p.xyz.map((x,j)=>(b.p.xyz[j]-x)/(b.p.t-a.p.t));
 for(let i=1;i+1<provenance.length;i++){
  const [a,b,c]=provenance.slice(i-1,i+2);
  if(![a,b,c].every(good))continue;
  const dt=b.p.t-a.p.t,dt2=c.p.t-b.p.t;
  if(!(dt>0&&dt2>0&&dt<=maxGap&&dt2<=maxGap))continue;
  if(a.source.frame>=b.source.frame||b.source.frame>=c.source.frame||a.source.gopro_frame>=b.source.gopro_frame||b.source.gopro_frame>=c.source.gopro_frame)continue;
  const p=b.p.xyz,u=v(a,b),w=v(b,c);
  if(Math.hypot(...u)>45||Math.hypot(...w)>45)continue;
  const [x,y,z]=p;let kind=null;
  if(z>=-.03&&z<=.14&&u[2]<-1&&w[2]>.5&&x>=0&&x<=10&&y>=0&&y<=20)kind='floor';
  else if(Math.abs(y-10)<=.3&&z>=.10&&z<=.94&&x>=0&&x<=10&&u[1]*w[1]<0&&Math.abs(u[1])>=2&&Math.abs(w[1])>=.5)kind='net';
  else if(z>=.10&&((Math.min(x,10-x)<=.16&&u[0]*w[0]<0&&Math.abs(u[0])>=2)||(Math.min(y,20-y)<=.16&&u[1]*w[1]<0&&Math.abs(u[1])>=2)))kind='wall_or_fence';
  if(!kind)continue;
  const impulse=Math.hypot(...w.map((q,j)=>q-u[j]+(j===2?4.905*(dt+dt2):0)));
  if(impulse<3)continue;
  if(out.some(e=>e.kind===kind&&Math.abs(e.t-b.p.t)<.10))continue;
  out.push({kind,t:b.p.t,readyAt:Math.max(...[a,b,c].map(q=>q.p.readyAt)),xyz:p,side:Math.sign(y-10),source:'two_source_rays_geometry',confirmed:false,support:[a,b,c].map(q=>({t:q.p.t,frame:q.source.frame,gopro_frame:q.source.gopro_frame,sep:q.source.sep,clockResidual:q.source.clockResidual})),impulse});
 }
 return out;
}
module.exports={surfaceEvidence};
