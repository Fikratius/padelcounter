'use strict';
// Recover only locally consistent measured candidate centers. This is a
// source-data audit, NOT validated ball identity or referee evidence.
function recoverSourceCandidates(frames,{maxGap=.10,maxSpeed=45,maxAcceleration=35,minSpeed=1,mergeDistance=.12,maxSeparation=.135,minScore=.5,minSupport=2}={}){
 const distance=(a,b)=>Math.hypot(...a.map((v,j)=>v-b[j]));
 const norm=a=>Math.hypot(...a),sub=(a,b)=>a.map((v,j)=>v-b[j]);
 const usable=c=>Array.isArray(c.xyz)&&c.xyz.length===3&&c.xyz.every(Number.isFinite)&&c.xyz[0]>=-.2&&c.xyz[0]<=10.2&&c.xyz[1]>=-.2&&c.xyz[1]<=20.2&&c.xyz[2]>=-.05&&c.xyz[2]<=7&&Number.isFinite(c.sep)&&c.sep>=0&&c.sep<=maxSeparation&&Number.isFinite(c.score)&&c.score>=minScore&&Number.isFinite(c.smooth)&&c.smooth>=minSupport;
 const rows=frames.map(f=>({...f,candidates:f.candidates.filter(usable)}));
 for(let i=0;i<rows.length;i++)if(!Number.isFinite(rows[i].t)||(i&&rows[i].t<=rows[i-1].t))throw Error('Non-monotonic candidate frames');
 const selected=[],rejected={unsupported:0,ambiguous:0,empty:0};
 for(let i=0;i<rows.length;i++){
  const b=rows[i];if(!b.candidates.length){rejected.empty++;continue;}
  const viable=[];
  for(const p of b.candidates){
   let best=null;
   for(let j=i-1;j>=0&&b.t-rows[j].t<=maxGap+1e-9;j--){const a=rows[j],dt=b.t-a.t;
    for(let k=i+1;k<rows.length&&rows[k].t-b.t<=maxGap+1e-9;k++){const c=rows[k],dt2=c.t-b.t;
     for(const q of a.candidates)for(const r of c.candidates){
      const v1=sub(p.xyz,q.xyz).map(x=>x/dt),v2=sub(r.xyz,p.xyz).map(x=>x/dt2);
      if(norm(v1)<minSpeed||norm(v2)<minSpeed||norm(v1)>maxSpeed||norm(v2)>maxSpeed)continue;
      const accel=sub(v2,v1).map(x=>x/((dt+dt2)/2));accel[2]+=9.81;
      const residual=norm(accel);if(residual>maxAcceleration)continue;
      if(!best||residual<best.residual)best={residual,anchorTimes:[a.t,c.t]};
     }
    }
   }
   if(best)viable.push({...p,...best});
  }
  if(!viable.length){rejected.unsupported++;continue;}
  // Distinct spatial alternatives must not be silently resolved by ranking.
  if(viable.some((p,j)=>viable.slice(j+1).some(q=>distance(p.xyz,q.xyz)>mergeDistance))){rejected.ambiguous++;continue;}
  viable.sort((a,b)=>a.residual-b.residual||a.sep-b.sep||b.score-a.score);
  selected.push({...viable[0],frame:b.frame,t:b.t,readyAt:viable[0].anchorTimes[1],confirmed:false,source:'archived_candidate_recovery'});
 }
 return {selected,rejected,frames:rows.length};
}
module.exports={recoverSourceCandidates};
