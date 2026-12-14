'use strict';
const {generate}=require('./mono_glass_ab');
const {fitMonoGlass}=require('../../engine/vision/mono-glass-fit');
const profile=require('./original-profile.json');
function run(){
 const rows=[];
 for(const kind of ['glass','back','inside','flight'])for(const fps of [60,120])for(const gap of [.04,.08,.16])for(const noise of [.15,.5,1.5])for(const seed of [71,931]){
  const x=generate(kind,fps,gap,noise,seed),o=fitMonoGlass(x.pre,x.post,{anchorFrames:x.anchorFrames}),plain=fitMonoGlass(x.pre,x.post);
  const target=kind==='glass'||kind==='back',hit=o.status==='conditional_glass';
  const correct=target&&hit&&o.surface===(kind==='glass'?'side10':'back20')&&Math.abs(o.t-.5)<=.04&&Math.hypot(...o.xyz.map((v,j)=>v-x.truth[j]))<=.25;
  if(hit&&(o.confirmed||o.scoreEligible||o.immSeedEligible||o.depthIdentified))throw Error('unsafe anchored fit');
  rows.push({kind,fps,gap,noise,seed,anchorFrames:x.anchorFrames.length,status:o.status,interiorCompetes:o.interiorCompetes,error:hit?Math.hypot(...o.xyz.map((v,j)=>v-x.truth[j])):null,correct,noncompeting:hit&&!o.interiorCompetes,plainNoncompeting:plain.status==='conditional_glass'&&!plain.interiorCompetes,delta:o.interiorAlternative?o.interiorAlternative.cost-o.cost:null});
 }
 const summary=Object.fromEntries(['glass','back','inside','flight'].map(k=>{const r=rows.filter(x=>x.kind===k);return [k,{count:r.length,anchors:r.filter(x=>x.anchorFrames>=2).length,conditional:r.filter(x=>x.status==='conditional_glass').length,noncompeting:r.filter(x=>x.noncompeting).length,plainNoncompeting:r.filter(x=>x.plainNoncompeting).length,correct:r.filter(x=>x.correct).length,status:r.reduce((s,x)=>(s[x.status]=(s[x.status]??0)+1,s),{})}];}));
 const x=generate('glass',120,.08,.15,71),bad=fitMonoGlass(x.pre,x.post,{anchorFrames:x.anchorFrames.map(f=>({...f,rayEvidence:f.rayEvidence.map(q=>({...q,provenance:'temporal_pixel_supported'}))}))});
 if(bad.status!=='anchor_support')throw Error('weak anchors accepted');
 return {profile,summary,rows,checks:{weakAnchorRejected:true,noCertification:true},limitations:['Synthetic projected rays with strict FOV, no real sensor images. Earlier stereo rays are generated only where both original camera fields overlap.','Interior alternatives sampled on a finite grid; noncompeting does not establish collision truth.','No automatic scoring or IMM seeding.']};
}
if(require.main===module)console.log(JSON.stringify(run(),null,2));
module.exports={run};
