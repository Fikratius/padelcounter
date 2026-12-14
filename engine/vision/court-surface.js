'use strict';
// FIP 2026 nominal enclosure, not a survey of this particular court.
// Coordinates x width 0..10, y length 0..20, z height. Both legal side
// layouts retained unless configured. Doors are not inferred from dimensions.
const R=.0325;
function surfaceKinds(axis,p,{variant='unknown',tolerance=.05}={}){
 if(![0,1].includes(axis)||!Array.isArray(p)||p.length!==3||!p.every(Number.isFinite)||!['unknown','stepped','full'].includes(variant)||!(tolerance>=0&&tolerance<=.25))return [];
 const [x,y,z]=p,d=Math.min(y,20-y),m=R+tolerance;
 if(x<-.1||x>10.1||y<-.1||y>20.1||z<R-tolerance)return [];
 const samples=axis===1?[{glass:3,top:4}]:[d-m,d,d+m].flatMap(a=>(variant==='unknown'?['stepped','full']:[variant]).map(v=>({glass:a<2?3:a<4?(v==='stepped'?2:3):0,top:a<2?4:3})));
 const k=new Set();
 for(const {glass,top} of samples){
  if(glass>0&&z<=glass+m)k.add('glass');
  if(z>=glass-m&&z<=top+m)k.add('fence');
  if(z>=top-m)k.add('clearance');
 }
 // Unknown central access: no reliable distinction between fence and door.
 if(axis===0&&Math.abs(y-10)<=2.2+m&&z<=2.2+m)k.add('unknown_access');
 return [...k];
}
function exitCandidate(a,b,{variant='unknown'}={}){
 if(![a,b].every(q=>q&&Number.isFinite(q.t)&&Array.isArray(q.xyz)&&q.xyz.length===3&&q.xyz.every(Number.isFinite))||b.t<=a.t||b.t-a.t>.1)return null;
 const hits=[];
 for(const [axis,bound,sign] of [[0,0,-1],[0,10,1],[1,0,-1],[1,20,1]]){
  if((a.xyz[axis]-bound)*sign>=0||(b.xyz[axis]-bound)*sign<=0)continue;
  const u=(bound-a.xyz[axis])/(b.xyz[axis]-a.xyz[axis]),p=a.xyz.map((x,j)=>x+u*(b.xyz[j]-x));
  const k=surfaceKinds(axis,p,{variant});
  if(k.length===1&&k[0]==='clearance')hits.push({kind:'exit_candidate',route:axis===1?'end':'side',t:a.t+u*(b.t-a.t),xyz:p,confirmed:false,scoreEligible:false});
 }
 return hits.length===1?hits[0]:null;
}
module.exports={surfaceKinds,exitCandidate};
