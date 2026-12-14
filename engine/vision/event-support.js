'use strict';
// Support is a fraction of alternative states, NOT independent evidence
// or a calibrated probability. Each state contributes at most once to
// a local event cluster. Preserve different surface/order hypotheses.
function aggregate(alternatives){
 if(!Array.isArray(alternatives)||!alternatives.length)return [];
 const groups=[];
 for(const a of alternatives){
  const events=a.impactHistory?.length?a.impactHistory:a.event?[a.event]:[];
  const seen=new Set();
  for(const e of events){
   if(!e||!Number.isFinite(e.t)||!Array.isArray(e.xyz)||e.xyz.length!==3||!e.xyz.every(Number.isFinite))continue;
   let g=groups.find(q=>q.event.kind===e.kind&&q.event.route===e.route&&Math.abs(q.event.t-e.t)<=.012&&Math.hypot(...q.event.xyz.map((x,i)=>x-e.xyz[i]))<=.20);
   if(!g){g={event:e,count:0};groups.push(g);}
   if(!seen.has(g)){seen.add(g);g.count++;}
  }
 }
 return groups.map(g=>({event:g.event,weight:g.count/alternatives.length}));
}
module.exports={aggregate};
