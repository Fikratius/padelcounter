'use strict';
const {simulated,baseline}=require('./glass_ray_fit_ab');
const {fitGlassRays,scanGlassRays}=require('../../engine/vision/glass-ray-fit');
function run(){
 const rows=[];
 for(const seed of [13,931,2026])for(const kind of ['back','side','inside','flight'])for(const fps of [60,120])for(const gap of [.08,.16,.24])for(const noise of [.5,1.5])for(const mono of [false,true]){
  const [pre,post]=simulated(kind,fps,gap,noise,mono,seed,false),o=fitGlassRays(pre,post),b=baseline(pre,post);
  const target=kind==='back'||kind==='side',expected=kind==='back'?'back20':'side10',hit=o.status==='hypothesis';
  const correct=target&&hit&&o.surface===expected&&Math.abs(o.t-.5)<=.04;
  rows.push({seed,kind,fps,gap,noise,mono,status:o.status,correct,wrong:hit&&!correct,baselineCorrect:!!b&&target&&b.surface===expected&&Math.abs(b.t-.5)<=.04});
 }
 const [a,b]=simulated('back',120,.16,.5,false,71,false),out=scanGlassRays([...a,...b],{minGap:.025});
 if(out.confirmed||out.identityCertified||out.events.some(e=>e.confirmed||e.identityCertified||e.readyAt<e.timeInterval[1]))throw Error('unsafe readiness');
 const summary=Object.fromEntries(['back','side','inside','flight'].map(k=>{const r=rows.filter(q=>q.kind===k);return [k,{count:r.length,correct:r.filter(x=>x.correct).length,wrong:r.filter(x=>x.wrong).length,baselineCorrect:r.filter(x=>x.baselineCorrect).length,status:r.reduce((s,x)=>(s[x.status]=(s[x.status]??0)+1,s),{})}];}));
 return {summary,rows,scanner:{eventCount:out.events.length,status:out.status},limitations:['Three additional deterministic noise seeds; synthetic projected rays only, 4px gate bypassed, same scenarios and development thresholds.','Not independent real-match validation; no confirmed contacts or point awards.']};
}
if(require.main===module)console.log(JSON.stringify(run(),null,2));
module.exports={run};
