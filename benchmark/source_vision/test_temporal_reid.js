'use strict';
const assert=require('node:assert/strict'),{associate}=require('../../engine/vision/temporal-reid'),o=require('../../engine/vision/observability');
function tests({associate,cameras,project},check){
 const emb=j=>Array.from({length:32},(_,i)=>+(i===j));
 function frame(t,p,id,e=0){
  const cs=cameras.filter(c=>c.side===Math.sign(p[1]-10)&&project(c,p).inFrame&&!project(c,p).tape);
  const rayEvidence=cs.map(c=>({camera:c.id,side:c.side,origin:c.o,direction:project(c,p).vec,angularSigma:.0001,provenance:'input_ray',readyAt:t,observationId:id+':'+c.id+':'+t}));
  return {t,readyAt:t,rayEvidence,embeddings:rayEvidence.map(r=>({camera:r.camera,observationId:r.observationId,vector:emb(e),modelId:'synthetic-control',pixelSupported:true,readyAt:t}))};
 }
 function scenario(kind,gap=.20){
  const hit=.15;
  const path=t=>{const d=t-hit;if(kind==='floor')return [5+.4*d,14+2*d,.0325+(d<0?-4:3)*d-4.905*d*d];if(kind==='glass')return [5,19.9675+(d<0?8:-6)*d,1.3+.6*d-4.905*d*d];if(kind==='handoff')return [5,8.5+12*t,1.2+.5*t-4.905*t*t];return [5+.4*t,14+2*t,1.5+.6*t-4.905*t*t];};
  const before=[0,.02,.04,.06].map(t=>frame(t,path(t),'old')),ts=[.06+gap,.08+gap,.10+gap,.12+gap];
  return {anchor:{id:'old',frames:before},candidates:[{id:'good',frames:ts.map(t=>frame(t,path(t),'good'))},{id:'bad',frames:ts.map(t=>frame(t,[path(t)[0]+2,path(t)[1],path(t)[2]],'bad'))}],asOf:ts.at(-1)};
 }
 const report=[];
 for(const kind of ['flight','floor','glass','handoff']){
  const x=scenario(kind),r=associate({...x,crossCameraValidated:true});
  if(kind==='glass')check(r.status==='insufficient_anchor','far glass must abstain');
  else check(r.status==='linked_hypothesis'&&r.candidateId==='good',kind+' '+JSON.stringify(r));
  check(!r.scoreEligible&&!r.identityCertified&&!r.confirmed,'no automatic score');
  if(kind==='floor')check(r.alternatives[0].event?.kind===kind,'contact path '+kind);
  if(kind==='handoff')check(r.alternatives[0].handoff,'pair handoff');
  report.push({kind,status:r.status,mode:r.alternatives?.[0]?.mode??null,handoff:r.alternatives?.[0]?.handoff??false,appearance:r.alternatives?.[0]?.appearance??null});
 }
 const x=scenario('flight'),a=x.candidates[0];
 check(associate({...x,candidates:[a,{...a,id:'duplicate'}]}).status==='ambiguous','ambiguous same motion');
 check(associate({...x,candidates:[x.candidates[1]]}).status==='unresolved','appearance cannot rescue impossible path');
 check(associate({...x,asOf:.25}).status==='unresolved','no future rays');
 const absent={...a,frames:a.frames.map(f=>({...f,embeddings:[]}))};
 check(associate({...x,candidates:[absent]}).status==='provisional_physics','no appearance no link');
 check(associate(scenario('handoff')).status==='provisional_physics','unvalidated camera transfer');
 const fake={...a,frames:a.frames.map(f=>({...f,rayEvidence:f.rayEvidence.map(r=>({...r,predicted:true}))}))};
 check(associate({...x,candidates:[fake]}).status==='unresolved','no predicted rays');
 const late={...a,frames:a.frames.map(f=>({...f,embeddings:f.embeddings.map(e=>({...e,readyAt:1}))}))};
 check(associate({...x,candidates:[late]}).status==='provisional_physics','no future appearance');
 return report;
}
const report=tests({associate,...o},(x,msg)=>assert(x,msg));console.log('TEMPORAL_REID '+JSON.stringify(report));

const {runMultimodal}=require('../../engine/integration/multimodal');const a=runMultimodal(),b=runMultimodal({reidRequests:[{anchor:null,candidates:[],asOf:0}]});assert.deepEqual(a.trajectory,b.trajectory);assert.deepEqual(a.contacts,b.contacts);assert.equal(b.reidentification[0].status,'insufficient_anchor');assert.equal(b.scoreEligible,false);
