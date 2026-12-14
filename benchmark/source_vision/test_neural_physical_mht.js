'use strict';
const assert=require('node:assert/strict'),{run}=require('../../engine/vision/neural-physical-mht'),o=require('../../engine/vision/observability');
function tests({run,cameras,project},check){
 const vector=j=>Array.from({length:32},(_,i)=>+(i===j));
 function fixture({gap=false,bounce=false,handoff=false,delayed=false}={}){
  const frames=[],truth=new Map();for(let i=0;i<30;i++){const t=i*.02,d=t-.25,p=handoff?[5,8+9*t,1.6+.5*t-4.905*t*t]:bounce?[5+.3*d,14+2*d,.0325+(d<0?-4:3)*d-4.905*d*d]:[5+.4*t,14+2*t,1.6+.6*t-4.905*t*t];
   const raw=[];if(!(gap&&i>=9&&i<=15))for(const c of cameras.filter(c=>c.side===Math.sign(p[1]-10)))for(const good of [true,false]){
    // Distractor is a high-scoring but temporally inconsistent spatial object.
    const q=good?p:[p[0]+(i%2?.65:-.65),p[1]+.3,p[2]+.2],g=project(c,q);if(!g.inFrame||g.tape)continue;
    const id=i+'/'+c.id+'/'+(good?'ball':'clutter');
    raw.push({camera:c.id,side:c.side,origin:c.o,direction:g.vec,angularSigma:.0001,observationId:id,readyAt:t,provenance:'input_ray',appearance:{observationId:id,score:good?(i%4===0?.12:.78):.93,vector:vector(good?0:1),modelId:'synthetic',pixelSupported:true,readyAt:delayed&&good?t+.04:t}});
   }truth.set(t,p);frames.push({t,candidates:raw});}
  return {frames,truth};
 }
 const report=[];
 for(const opt of [{},{gap:true},{bounce:true},{handoff:true},{delayed:true}]){
  const {frames}=fixture(opt),asOf=frames.at(-1).t+.05,r=run(frames,{asOf});
  let correct=0,wrong=0,missing=0;
  for(const f of r.rows){if(!f.selected)missing++;else if(f.selected.observationIds.every(id=>id.endsWith('/ball')))correct++;else wrong++;}
  check(correct>=12,'recover measured ball '+JSON.stringify({opt,correct,wrong,missing}));
  check(wrong<=2,'reject clutter '+JSON.stringify({opt,correct,wrong}));
  check(r.rows.every(f=>!f.scoreEligible&&!f.identityCertified&&(!f.selected||f.selected.observed)),'advisory measured only');
  check(r.paths.every(p=>p.path.every(f=>f.observationIds===undefined&&f.ids.every(id=>frames.find(x=>x.t===f.t).candidates.some(r=>r.observationId===id)))),'no invented IDs');
  if(opt.gap)check(r.rows.slice(9,16).every(f=>!f.selected),'no observations in dropout');
  check(r.revisions.every(q=>q.readyAt===asOf&&q.t>=asOf-.5-1e-8&&!q.newMeasurement&&!q.scoreEligible&&q.observationIds.every(id=>frames.find(x=>x.t===q.t).candidates.some(r=>r.observationId===id))),'bounded retrospective measured IDs');
  const physical=run(frames,{asOf,neuralWeight:0,embeddingWeight:0});
  function count(rows){let correct=0,wrong=0,missing=0;for(const f of rows){if(!f.selected)missing++;else if(f.selected.observationIds.every(id=>id.endsWith('/ball')))correct++;else wrong++;}return {correct,wrong,missing};}
  const neuralOnly=frames.map(f=>{const cs=f.candidates.filter(r=>r.appearance.readyAt<=asOf&&r.appearance.score>=.5),by=new Map();for(const r of cs)if(!by.has(r.camera)||r.appearance.score>by.get(r.camera).appearance.score)by.set(r.camera,r);return {selected:by.size?{observationIds:[...by.values()].map(r=>r.observationId)}:null};});
  const revisedCorrect=r.revisions.filter(q=>q.observationIds.every(id=>id.endsWith('/ball'))).length;
  report.push({opt,correct,wrong,missing,physicsOnly:count(physical.rows),neuralOnly:count(neuralOnly),revisions:r.revisions.length,revisedCorrect,diagnostics:r.diagnostics});
 }
 const {frames}=fixture({delayed:true});const t=.30;
 const a=run(frames,{asOf:t}),b=run(frames.filter(f=>f.t<=t).map(f=>({...f,candidates:f.candidates.map(r=>({...r,appearance:r.appearance.readyAt<=t?r.appearance:undefined}))})),{asOf:t});
 check(JSON.stringify(a)===JSON.stringify(b),'no future evidence');
 const f=frames[0],overflow=run([{...f,candidates:Array.from({length:9},(_,i)=>({...f.candidates[0],observationId:'dup'+i}))}],{asOf:1});
 check(overflow.rows[0].status==='candidate_budget_exceeded','overflow explicit');
 return report;
}
console.log('NEURAL_PHYSICAL_MHT '+JSON.stringify(tests({run,...o},(x,msg)=>assert(x,msg))));

const {runMultimodal}=require('../../engine/integration/multimodal');const a=runMultimodal(),b=runMultimodal({neuralMHT:{frames:[],options:{asOf:0}}});assert.deepEqual(a.trajectory,b.trajectory);assert.deepEqual(a.contacts,b.contacts);assert.equal(b.neuralMHT.scoreEligible,false);
