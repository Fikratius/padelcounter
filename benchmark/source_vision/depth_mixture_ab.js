'use strict';
const {createIMMFlightTracker}=require('../../engine/vision/imm-flight');
const {splitDepth,mixtureSummary}=require('../../engine/vision/depth-mixture');
const profile=require('./original-profile.json');
const a=profile.yawDegrees*Math.PI/180,fx=profile.width/(2*Math.tan(profile.hfov*Math.PI/360)),fy=profile.height/(2*Math.tan(profile.vfov*Math.PI/360));
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=a=>Math.hypot(...a);
const cameras=[1,-1].flatMap(side=>[-1,1].map((y,i)=>{const f=[side*Math.cos(a),y*Math.sin(a),0];return {camera:(side===1?'П':'Л')+(i+1),side,origin:[-side*.045,y*profile.baselineMeters/2,profile.mountHeightMeters],f,right:[-f[1],f[0],0]}}));
function generate({kind='flight',fps=120,seed=71,noise=.25,drop=.30,blank=false}={}){
 let z=seed;const rand=()=>{z=(Math.imul(z,1664525)+1013904223)>>>0;return(z/4294967296-.5)*2;};
 const start=.15,end=start+drop,impact=.32,frames=[],truth=[];
 for(let i=0;i<=Math.floor((end+.15)*fps);i++){
  const t=i/fps,d=t-impact;
  const p=kind==='net'?[5.06,10.0325+(d<0?-5:1.75)*d,.76+.12*d-4.905*d*d]:kind==='inside'?[5+.35*t,12.4+2*t,.9+(d<0?-3:2.1)*d-4.905*d*d]:kind==='floor'?[5+.35*t,12.4+2*t,.0325+(d<0?-3:2.1)*d-4.905*d*d]:kind==='back'?[5+.3*d,19.9675+(d<0?5:-3.5)*d,1.3+.5*d-4.905*d*d]:[5+.35*t,12.4+3*t,1.5+2.5*t-4.905*t*t];
  const v=[p[1]-10,p[0]-5,p[2]],raw=[];
  for(const cam of cameras.filter(c=>c.side===1)){
   const D=v.map((x,j)=>x-cam.origin[j]),depth=dot(D,cam.f);
   const u=profile.width/2+fx*dot(D,cam.right)/depth+noise*rand(),q=profile.height/2-fy*D[2]/depth+noise*rand();
   if(depth<=.045||u<0||u>=profile.width||q<0||q>=profile.height)continue;
   if(t>=start&&t<end&&(blank||cam.camera!=='П2'))continue;
   const h=(u-profile.width/2)/fx,vert=(profile.height/2-q)/fy;
   raw.push({camera:cam.camera,side:cam.side,origin:cam.origin,direction:[cam.f[0]+h*cam.right[0],cam.f[1]+h*cam.right[1],vert],angularSigma:Math.max(.15,noise/Math.sqrt(3))/Math.min(fx,fy)});
  }
  frames.push({t,rayEvidence:raw});truth.push(p);
 }
 return {frames,truth,start,end};
}
function evaluate(x,depthMixture,depthAgeOnly=false){
 const tr=createIMMFlightTracker({temporal:true,depthMixture,depthAgeOnly}),out=x.frames.map(f=>tr.step(f));
 let correct=0,wrong=0,missing=0,retained=0,covered=0,ambiguous=0,multiple=0,coast=0,maxBranches=0;
 const pre=out.filter(r=>r.t<x.start&&r.trackId).at(-1)?.trackId;
 let returnDelay=null,returnSameId=false;
 for(let i=0;i<out.length;i++){
  const r=out[i],truth=x.truth[i],f=x.frames[i];
  if(r.confirmed||r.identityCertified||r.hypotheses.some(h=>h.confirmed))throw Error('unsafe depth hypothesis');
  if(f.t>=x.start&&f.t<x.end){
   if(r.xyz){if(norm(r.xyz.map((v,j)=>v-truth[j]))<=.25)correct++;else wrong++;}else missing++;
   const h=r.hypotheses??[];
   if(h.length){retained++;if(h.some(q=>norm(q.xyz.map((v,j)=>v-truth[j]))<=.25))covered++;}
   if(h.length>1)multiple++;
   maxBranches=Math.max(maxBranches,h.length);ambiguous+=+(r.status==='ambiguous');coast+=+(r.predicted===true);
  }
  if(f.t>=x.end&&returnDelay===null&&r.xyz&&norm(r.xyz.map((v,j)=>v-truth[j]))<=.25){returnDelay=f.t-x.end;returnSameId=pre!==undefined&&r.trackId===pre;}
 }
 return {correct,wrong,missing,retained,covered,ambiguous,multiple,coast,maxBranches,returnDelay,returnSameId};
}
function run(){
 const rows=[];
 for(const kind of ['flight','floor','back'])for(const fps of [60,120])for(const drop of [.24,.40])for(const noise of [.15,.5])for(const seed of [71,931]){
  const x=generate({kind,fps,drop,noise,seed});rows.push({kind,fps,drop,noise,seed,base:evaluate(x,false),ageOnly:evaluate(x,false,true),next:evaluate(x,true)});
 }
 const controls=[];
 for(const fps of [60,120]){
  const x=generate({fps,drop:.40,blank:true}),tr=createIMMFlightTracker({temporal:true,depthMixture:true}),out=x.frames.map(f=>tr.step(f));
  controls.push({fps,lateBlankHypotheses:out.filter(r=>r.t>x.start+.12+1/fps&&r.t<x.end&&r.hypotheses.length).length,blankObserved:out.filter(r=>r.t>=x.start&&r.t<x.end&&r.observed).length});
 }
 const P=Array.from({length:6},(_,i)=>Array.from({length:6},(_,j)=>i===j?(i<3?.04:1):0)),s={x:[5,13,1.2,0,3,0],P,logWeight:0};
 const ray={camera:'П2',side:1,origin:[-.045,.06,.76],direction:[3,0,.44],angularSigma:.0005};
 const m=splitDepth(s,ray,1),q=mixtureSummary(m,[ray]);
 if(m.length!==3||Math.max(...q.center.map((v,i)=>Math.abs(v-s.x[i])))>1e-10||Math.max(...q.covariance.flatMap((r,i)=>r.map((v,j)=>Math.abs(v-P[i][j]))))>1e-10)throw Error('mixture moment preservation failed');
 const summary=Object.fromEntries(['flight','floor','back'].map(k=>{const r=rows.filter(x=>x.kind===k),agg=key=>Object.fromEntries(['correct','wrong','missing','retained','covered','ambiguous','multiple','coast'].map(f=>[f,r.reduce((s,x)=>s+x[key][f],0)]).concat([['returnSameId',r.filter(x=>x[key].returnSameId).length],['returned',r.filter(x=>x[key].returnDelay!==null).length]]));return [k,{count:r.length,base:agg('base'),ageOnly:agg('ageOnly'),next:agg('next')}];}));
 return {profile,summary,rows,controls,checks:{momentPreservation:true},limitations:['Synthetic projected rays within nominal original camera FOV; no raw sensor pixels or real scores.','Age-only ablation uses the same extended retention and branch covariance budget, without depth splitting or aggregate ambiguity.','Hypothesis coverage counts any center within 25cm and is not unique depth accuracy.','No automatic scoring or identity certification.']};
}
if(require.main===module)console.log(JSON.stringify(run(),null,2));
module.exports={generate,evaluate,run};
