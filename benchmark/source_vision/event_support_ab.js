'use strict';
const fs=require('node:fs'),zlib=require('node:zlib'),readline=require('node:readline');
const {collect}=require('../../engine/vision/event-history');
const {aggregate}=require('../../engine/vision/event-support');
async function run(input,out){
 const modes={base:new Map(),aggregate:new Map()};let frames=0;
 for await(const l of readline.createInterface({input:fs.createReadStream(input).pipe(zlib.createGunzip()),crlfDelay:Infinity})){
  if(!l)continue;
  const r=JSON.parse(l);if(r.frame!==frames++)throw Error('frame gap');
  const hs=r.alternatives;
  const base=hs.flatMap(a=>(a.impactHistory?.length?a.impactHistory:[a.event]).map(event=>({event,weight:1/Math.max(1,hs.length)})));
  for(const [k,hypotheses] of [['base',base],['aggregate',aggregate(hs)]]){
   for(const e of collect({trajectory:[{t:r.t,readyAt:r.trackingReadyAt??r.readyAt,hypotheses}]})){
    const key=JSON.stringify([e.kind,e.t,e.side,e.xyz]);if(!modes[k].has(key))modes[k].set(key,e);
   }
  }
 }
 const lanes={};for(const [k,v] of Object.entries(modes)){const kinds={};for(const e of v.values())kinds[e.kind]=(kinds[e.kind]??0)+1;lanes[k]={count:v.size,kinds,events:[...v.values()]};}
 const result={frames,lanes,scoreEligible:false,limitations:['Same saved MHT paths; only advisory event extraction replayed.','Correlated state support is not independent measurement.','No winner or full score inferred.']};
 fs.writeFileSync(out,JSON.stringify(result,null,2));
 console.log(JSON.stringify({frames,lanes:Object.fromEntries(Object.entries(lanes).map(([k,v])=>[k,{count:v.count,kinds:v.kinds}]))}));
}
run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
