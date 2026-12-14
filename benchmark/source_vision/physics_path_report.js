'use strict';
// Evaluate competing physical paths AFTER inference; no labels or manual
// outcomes are consumed by the tracker. None of these counts is a point.
const fs=require('node:fs'),zlib=require('node:zlib'),readline=require('node:readline');
const {interpret,compareOrders}=require('../../engine/rally/physical-path');
const inc=(c,k)=>c[k]=(c[k]??0)+1;
const stamp=t=>[Math.floor(t/3600),Math.floor(t/60)%60,Math.floor(t)%60].map(n=>String(n).padStart(2,'0')).join(':');
async function run(input,out){
 const counts={},events=new Map(),seqs=new Map();let frames=0;
 for await(const l of readline.createInterface({input:fs.createReadStream(input).pipe(zlib.createGunzip()),crlfDelay:Infinity})){
  if(!l)continue;
  const r=JSON.parse(l);if(r.frame!==frames++)throw Error('frame gap');
  for(const a of r.alternatives){
   if(a.spinMode)inc(counts,'spin:'+a.spinMode);
   if(a.outside)inc(counts,'outsideHypothesisRows');
   const h=a.impactHistory??[];
   for(const e of h){
    if(e.confirmed!==false)throw Error('unexpected verified event');
    const k=e.kind+':'+Math.round(e.t*50)+':'+e.xyz.map(x=>Math.round(x*10)).join(':');
    if(!events.has(k))events.set(k,e);
   }
   if(h.length<2)continue;
   const k=h.map(e=>e.kind+':'+Math.round(e.t*50)+':'+Math.sign(e.xyz[1]-10)).join('/');
   if(seqs.has(k))continue;
   const q={events:h,conditionalByHitter:[-1,1].map(lastHitter=>({lastHitter,...interpret(h,{lastHitter})}))};
   seqs.set(k,q);
  }
 }
 const kinds={};for(const e of events.values())inc(kinds,e.kind);
 const sequences=[...seqs.values()],orderCounts={};
 for(const q of sequences)inc(orderCounts,q.events.map(e=>e.kind).join(' -> '));
 const examples=sequences.filter(q=>q.events.some(e=>e.kind==='floor')&&q.events.some(e=>['glass','fence'].includes(e.kind))).slice(0,20).map(q=>({...q,range:[stamp(Math.max(0,q.events[0].t-2)),stamp(q.events.at(-1).t+3)]}));
 fs.writeFileSync(out,JSON.stringify({frames,counts,kinds,orderCounts,uniqueSequences:seqs.size,examples,scoreEligible:false,limitations:['Counts are quantized advisory path hypotheses, not unique true physical events.','Alternative paths are correlated and may contradict each other.','Conditional rule outcome is not a point.','No true observed line survey or complete match context.']},null,2));
 console.log(JSON.stringify({frames,counts,kinds,orderCounts,uniqueSequences:seqs.size,examples:examples.slice(0,3)}));
}
run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
