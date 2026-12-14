'use strict';
const assert=require('node:assert/strict'),{fitTemporal}=require('../../engine/vision/temporal-ray'),{createIMMFlightTracker}=require('../../engine/vision/imm-flight'),{uniqueStereo}=require('../../engine/vision/ray-flight');
const {pair}=require('../../research/optics-lab/asymmetric'),{originalConfig}=require('./virtual_four');
const cams=pair(originalConfig,1),p=t=>[5+1*t,18.4+1.5*t,1.4+1*t-4.905*t*t];
const rows=Array.from({length:31},(_,i)=>{const t=i/120,x=p(t),opt=[x[1]-10,x[0]-5,x[2]];return {t,rayEvidence:cams.map(c=>{const origin=[c.position.x,c.position.y,c.position.z];return {camera:c.id,side:c.s,origin,direction:opt.map((v,i)=>v-origin[i]),angularSigma:.0005};})};});
assert.equal(rows.filter(r=>uniqueStereo(r.rayEvidence)).length,0);
const f=fitTemporal(rows);assert(f);assert(Math.hypot(...f.x.slice(0,3).map((x,i)=>x-p(f.t)[i]))<.01);assert(f.sigma>0);
assert(!fitTemporal(rows.map(f=>({...f,rayEvidence:f.rayEvidence.slice(0,1)}))));
assert(!fitTemporal(rows.map(f=>({...f,rayEvidence:[...f.rayEvidence,f.rayEvidence[0]]}))));
const a=createIMMFlightTracker({temporal:true});const out=rows.map(f=>a.step(f));assert(out.some(q=>q.status==='temporal'));assert(out.every(q=>!q.confirmed&&!q.identityCertified));assert(out.filter(q=>q.status==='temporal').every(q=>!q.stereoObserved));
console.log('TEMPORAL_UNIT '+JSON.stringify({frames:rows.length,standaloneStereo:rows.filter(r=>uniqueStereo(r.rayEvidence)).length,fitSigma:f.sigma,temporal:out.filter(r=>r.status==='temporal').length,weak:out.filter(r=>r.status==='weak_stereo').length}));

 // Exact optical-center rays only: no visibility, blur or detector claims.
const {fitRecentTemporal}=require('../../engine/vision/temporal-ray');
for(const fps of [60,120])for(const kind of ['floor','racket','back','flight']){
 const samples=Array.from({length:Math.floor(.28*fps)+1},(_,i)=>{
  const t=i/fps,d=t-.10;
  const opt=kind==='floor'?[5+3*d,.2+d,.0325+(d<0?-5:3.5)*d-4.905*d*d]:
   kind==='racket'?[5+(d<0?5:-3.5)*d,.2+d,1.4+d-4.905*d*d]:
   kind==='back'?[9.9675+(d<0?5:-3.5)*d,.2+d,1.4+d-4.905*d*d]:
   [5+3*d,.2+d,1.4+d-4.905*d*d];
  return {t,truth:[opt[1]+5,opt[0]+10,opt[2]],rayEvidence:cams.map(c=>{
   const origin=[c.position.x,c.position.y,c.position.z];
   return {camera:c.id,side:c.s,origin,direction:opt.map((v,k)=>v-origin[k]),angularSigma:.0001};
  })};
 });
 const old=fitTemporal(samples),next=fitRecentTemporal(samples);
 assert(next,kind+' '+fps);
 if(kind==='flight'){assert.deepEqual(next,old);}else{assert(!old);assert(next.reacquired);}
 assert(Math.hypot(...next.x.slice(0,3).map((v,k)=>v-samples.at(-1).truth[k]))<.12);
 assert(!next.confirmed);
 assert(!fitRecentTemporal(samples.map(s=>({...s,rayEvidence:s.rayEvidence.slice(0,1)}))));
}
console.log('Temporal suffix reacquisition: exact-ray impact cases and mono-only rejection passed');
