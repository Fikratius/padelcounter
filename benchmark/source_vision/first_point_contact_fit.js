'use strict';
// Measured virtual rays only. Offline contact fits, with holdout and
// competing free flight. No score, author outcomes or labels enter fit.
const fs=require('node:fs');
const {ray}=require('../../engine/vision/ray-flight');
const {solve}=require('../../engine/vision/glass-ray-fit');
const norm=x=>Math.hypot(...x),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
function residual(f,t,samples){
 if(!f)return null;
 const e=samples.map(s=>{
  const d=s.t-t,v=f.velocity[s.arc],p=f.position.map((x,j)=>x+d*v[j]-(j===2?4.905*d*d:0));
  const q=p.map((x,j)=>x-s.r.origin[j]),depth=dot(q,s.r.direction);
  return depth>0?norm(q.map((x,j)=>x-depth*s.r.direction[j]))/Math.max(.003,depth*s.r.angularSigma):Infinity;
 });
 const rms=Math.sqrt(e.reduce((a,x)=>a+x*x,0)/e.length);
 return Number.isFinite(rms)?rms:null;
}
function scan(rows,start,end,kind){
 const frames=rows.filter(q=>q.t>=start-1e-8&&q.t<=end+1e-8&&q.rayEvidence.length);
 const samples=frames.flatMap((q,i)=>q.rayEvidence.map(r=>({t:q.t,arc:0,r:ray(r),test:i%4===0})));
 const report={kind,start,end,frames:frames.length,rays:samples.length,fit:null,confirmed:false,scoreEligible:false};
 if(frames.length<8)return report;
 let best=null,attempts=0,valid=0;
 const surface=kind==='floor'?{axis:2,p:.0325}:{axis:1,p:10-.0325};
 const free=solve(samples.filter(s=>!s.test),(start+end)/2,null,false);
 report.freeTestRms=residual(free,(start+end)/2,samples.filter(s=>s.test));
 for(let t=start+.055;t<=end-.055;t+=.005){
  const all=samples.map(s=>({...s,arc:+(s.t>=t)})),tr=all.filter(s=>!s.test),te=all.filter(s=>s.test);
  const counts=[0,1].map(k=>new Set(tr.filter(s=>s.arc===k).map(s=>s.t)).size);
  if(counts.some(n=>n<3))continue;
  attempts++;
  const f=solve(tr,t,surface,true);if(!f)continue;
  const [u,v]=f.velocity,axis=surface.axis,sgn=kind==='floor'?1:-1;
  if(u[axis]*sgn>=-.3||v[axis]*sgn<-.05||norm(u)>45||norm(v)>45||f.sigma>.4||f.position[0]<0||f.position[0]>10||f.position[1]<0||f.position[1]>20||f.position[2]<.03||f.position[2]>.92&&kind==='net')continue;
  if(kind==='floor'&&(-v[2]/u[2]<.1||-v[2]/u[2]>1.1))continue;
  const rms=residual(f,t,te);if(rms===null)continue;valid++;
  const q={t,xyz:f.position,velocity:f.velocity,sigma:f.sigma,trainChi:f.chi,testRms:rms,trainCounts:counts};
  if(!best||q.trainChi<best.trainChi)best=q;
 }
 const supported=!!best&&best.trainChi<=5&&best.testRms<=5&&Number.isFinite(report.freeTestRms)&&report.freeTestRms>best.testRms*1.5;
 return {...report,attempts,valid,fit:best,status:supported?'conditional_contact':'review',limitations:['Candidate time chosen using training residual only; interleaved rays held out, same archive not independent sensor.','Approximate optics and source reconstruction.','No complete contact context or ball identity.']};
}
function run(input,out){
 const r=JSON.parse(fs.readFileSync(input)),result={};
 for(const [k,rows] of Object.entries(r.modes)){
  result[k]=[
   scan(rows,178.40,178.90,'floor'),
   scan(rows,195.70,196.35,'net'),
   scan(rows,195.50,196.35,'net')
  ];
 }
 fs.writeFileSync(out,JSON.stringify(result,null,2));console.log(JSON.stringify(result));
}
if(require.main===module)run(...process.argv.slice(2));
module.exports={scan};
