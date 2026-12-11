'use strict';
// Bounded beam-search MHT for archived 3D source candidates. Advisory only.
function trackHypotheses(frames,{beam=8,maxCandidates=8,history=12,maxGap=.10,maxSpeed=45,maxAcceleration=35,margin=.75,minSupport=4,mergeDistance=.12}={}){
 if(!Number.isInteger(beam)||beam<2||beam>64||!Number.isInteger(maxCandidates)||maxCandidates<1||maxCandidates>64||!Number.isInteger(history)||history<minSupport||history>64)throw Error('invalid budget');
 const norm=a=>Math.hypot(...a),sub=(a,b)=>a.map((x,i)=>x-b[i]);
 let active=[],last=-Infinity,checks=0,peak=0,overflow=0;const decisions=[];
 for(const f of frames){
  if(!Number.isFinite(f.t)||f.t<=last)throw Error('non-monotonic time');last=f.t;
  const all=f.candidates.filter(c=>Array.isArray(c.xyz)&&c.xyz.length===3&&c.xyz.every(Number.isFinite)&&c.xyz[0]>=-.2&&c.xyz[0]<=10.2&&c.xyz[1]>=-.2&&c.xyz[1]<=20.2&&c.xyz[2]>=-.05&&c.xyz[2]<=7&&Number.isFinite(c.sep)&&c.sep>=0&&c.sep<=.135&&Number.isFinite(c.score)&&c.score>=.5&&c.smooth>=2).sort((a,b)=>b.score-a.score||a.sep-b.sep);
  if(all.length>maxCandidates){overflow++;active=[];continue;}
  const cs=all.map((c,i)=>({...c,t:f.t,frame:f.frame,key:i}));const next=[];
  const quality=c=>Math.min(1,c.score)-c.sep;
  for(const h of active){const a=h.path.at(-1),dt=f.t-a.t;if(dt>maxGap+1e-9)continue;
   if(!cs.length){next.push(h);continue;}
   for(const c of cs){checks++;const v=sub(c.xyz,a.xyz).map(x=>x/dt);if(norm(v)>maxSpeed||norm(v)<1)continue;
    let residual=0;if(h.velocity){const d=sub(v,h.velocity);d[2]+=9.81*(dt+h.dt)/2;residual=norm(d)/((dt+h.dt)/2);if(residual>maxAcceleration)continue;}
    next.push({path:[...h.path,c].slice(-history),velocity:v,dt,score:h.score+quality(c)-residual/maxAcceleration*.5});
   }
   // permit missed observations, with a penalty
   next.push({...h,score:h.score-.8});
  }
  for(const c of cs)next.push({path:[c],velocity:null,dt:null,score:quality(c)});
  next.sort((a,b)=>b.score-a.score);active=[];
  for(const h of next){if(active.some(q=>q.path.length===h.path.length&&q.path.every((p,i)=>p.t===h.path[i].t&&p.key===h.path[i].key)))continue;active.push(h);if(active.length===beam)break;}
  peak=Math.max(peak,active.length);
  const best=active[0];if(!best||best.path.length<minSupport||best.path.at(-1).t!==f.t)continue;
  const p=best.path.at(-1),other=active.find(h=>h.path.at(-1).t===f.t&&norm(sub(h.path.at(-1).xyz,p.xyz))>mergeDistance);
  // Pruning may hide alternatives: output only provisional, never confirmed.
  const gap=other?best.score-other.score:null;
  if(gap!==null&&gap<margin)continue;
  decisions.push({t:f.t,frame:f.frame,xyz:p.xyz,readyAt:f.t,support:best.path.length,scoreGap:gap,confirmed:false,source:'bounded_mht_candidate'});
 }
 return {decisions,checks,peak,overflow,frames:frames.length};
}
module.exports={trackHypotheses};
