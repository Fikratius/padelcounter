'use strict';
// Candidate contacts from delayed MHT coordinates, never confirmed FIP events.
function contactCandidates(points,{maxGap=.12,minChange=3,racketSigmaMultiplier=0,racketDiagnostics=null}={}){
 const out=[];
 for(let i=1;i+1<points.length;i++){
  const [a,b,c]=points.slice(i-1,i+2),dt=b.t-a.t,dt2=c.t-b.t;
  if(!(dt>0&&dt<=maxGap+1e-9&&dt2>0&&dt2<=maxGap+1e-9))continue;
  const v=b.xyz.map((x,j)=>(x-a.xyz[j])/dt),w=c.xyz.map((x,j)=>(x-b.xyz[j])/dt2),d=w.map((x,j)=>x-v[j]+(j===2?4.905*(dt+dt2):0));
  if(Math.hypot(...d)<minChange||Math.hypot(...v)>45||Math.hypot(...w)>45)continue;
  const [x,y,z]=b.xyz;let kind=null;
  if(z<=.18&&v[2]<-1&&w[2]>.5)kind='ground_candidate';
  else if(Math.abs(y-10)<=.45&&z>=.10&&z<=.94&&v[1]*w[1]<0&&Math.abs(v[1])>=2&&Math.abs(w[1])>=.5)kind='net_candidate';
  else if((Math.min(x,10-x)<=.25&&v[0]*w[0]<0&&Math.abs(v[0])>=2)||(Math.min(y,20-y)<=.25&&v[1]*w[1]<0&&Math.abs(v[1])>=2))kind='wall_or_fence_candidate';
  else if(z>=.3&&z<=3.5&&Math.abs(y-10)>.5&&Math.min(x,10-x,y,20-y)>.4&&Math.hypot(...d)>=8)kind='possible_racket_candidate';
  if(kind==='possible_racket_candidate'&&racketSigmaMultiplier>0){
   if(racketDiagnostics)racketDiagnostics.evaluated=(racketDiagnostics.evaluated??0)+1;
   // The middle position occurs in both slopes. Use a conservative
   // additive scale proxy, not an independence or calibrated error claim.
   const valid=[a,b,c].every(p=>Number.isFinite(p.sigma)&&p.sigma>0);
   const scale=valid?a.sigma/dt+b.sigma*(1/dt+1/dt2)+c.sigma/dt2:Infinity;
   if(Math.hypot(...d)-racketSigmaMultiplier*scale<8){
    if(racketDiagnostics)racketDiagnostics.rejected=(racketDiagnostics.rejected??0)+1;
    continue;
   }
  }
  if(kind)out.push({kind,t:b.t,readyAt:Math.max(a.readyAt,b.readyAt,c.readyAt),xyz:b.xyz,side:Math.sign(y-10),confirmed:false,source:'mht_contact_candidate',support:[a.t,b.t,c.t]});
 }
 return out;
}
module.exports={contactCandidates};
