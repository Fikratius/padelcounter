'use strict';
const {runMultimodal}=require('../../engine/integration/multimodal');
const {simulated}=require('./glass_ray_fit_ab');
const profile=require('./original-profile.json');
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=a=>Math.hypot(...a);
const angle=profile.yawDegrees*Math.PI/180,fx=profile.width/(2*Math.tan(profile.hfov*Math.PI/360)),fy=profile.height/(2*Math.tan(profile.vfov*Math.PI/360));
const cameras=[1,-1].flatMap(s=>[-1,1].map((y,i)=>{const f=[s*Math.cos(angle),y*Math.sin(angle),0];return {id:(s===1?'П':'Л')+(i+1),s,position:[-s*.045,y*profile.baselineMeters/2,profile.mountHeightMeters],forward:f,right:[-f[1],f[0],0]}}));
function rng(seed){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return (seed+.5)/4294967296;};}
function synth(kind,fps,diameter,contrast,seed,withBall=true,hybrid=false){
 const [pre,post]=simulated(kind,fps,.12,.5,false,seed,false),observed=[...pre,...post],random=rng(seed+99);
 // Render weak spots on original angular grid; ROI and motion proposals
 // are truth-informed development priors, not autonomous detector output.
 const windows=[];
 for(const arc of [pre,post])for(const cam of cameras){
  const pts=arc.flatMap(f=>{const r=f.rayEvidence.find(r=>r.camera===cam.id);if(!r)return [];
   const d=dot(r.direction,cam.forward);return [{t:f.t,u:profile.width/2+fx*dot(r.direction,cam.right)/d,v:profile.height/2-fy*r.direction[2]/d}];});
  for(let i=0;i<pts.length;i+=7){
   const ps=pts.slice(i,i+7);if(ps.length<3)continue;
   const first=ps[0],last=ps.at(-1),dt=last.t-first.t;
   const x0=Math.max(0,Math.floor(Math.min(...ps.map(p=>p.u))-9)),y0=Math.max(0,Math.floor(Math.min(...ps.map(p=>p.v))-9));
   const width=Math.min(profile.width-x0,Math.ceil(Math.max(...ps.map(p=>p.u))-x0+10)),height=Math.min(profile.height-y0,Math.ceil(Math.max(...ps.map(p=>p.v))-y0+10));
   if(width<14||height<14||width>90||height>90)continue;
   const sigma=diameter/2.355,noise=4;
   const frames=ps.map(p=>{const pixels=new Float64Array(width*height);
    for(let j=0;j<pixels.length;j++){const x=j%width,y=Math.floor(j/width),n=noise*Math.sqrt(-2*Math.log(random()))*Math.cos(2*Math.PI*random());
     pixels[j]=n+(withBall?contrast*Math.exp(-((x-(p.u-x0))**2+(y-(p.v-y0))**2)/(2*sigma*sigma)):0);}
    return {t:p.t,width,height,pixels};});
   const vx=(last.u-first.u)/dt,vy=(last.v-first.v)/dt,proposals=[];
   for(const dx of [-1,0,1])for(const dy of [-1,0,1])for(const du of [-15,0,15])for(const dv of [-15,0,15])proposals.push({x:first.u-x0+dx,y:first.v-y0+dy,vx:vx+du,vy:vy+dv});
   windows.push({camera:cam.id,roi:[x0,y0],frames,proposals,noise});
  }
 }
 const map=new Map(observed.map(f=>[f.t,f]));
 const frames=[];for(let i=Math.round(observed[0].t*fps);i<=Math.round(observed.at(-1).t*fps);i++){const t=i/fps;const orig=map.get(t)?.rayEvidence??[];frames.push({t,rayEvidence:hybrid&&i%3!==0?orig:[]});}
 const micXYZ=[5,10,.76],point=kind==='side'?[9.9675,17,1.3]:[5,19.9675,1.3],arrival=.5+norm(point.map((x,j)=>x-micXYZ[j]))/343;
 const hz=16000,pcm=Array.from({length:320},(_,i)=>Math.sin(2*Math.PI*3200*i/hz)*Math.exp(-i/80));
 const audio={clockCertified:true,availableThrough:1.2,micXYZ,clockSigma:.003,events:[{t:arrival,readyAt:arrival+.02,observed:true,hz,pcm}]};
 return {frames,cameras,pixelWindows:windows,calibration:profile,audio};
}
function run(){
 const cases=[];
 for(const hybrid of [false,true])for(const kind of ['back','side','inside','flight'])for(const fps of [60,120])for(const diameter of [2,3])for(const contrast of [10,20]){
  const input=synth(kind,fps,diameter,contrast,71,true,hybrid),o=runMultimodal(input),baseline=runMultimodal({...input,pixelWindows:[]});
  if(o.confirmed||o.scoreEligible||o.contacts.some(e=>e.confirmed||e.scoreEligible||e.identityCertified||e.acoustic?.glassClassVerified))throw Error('unsafe fusion');
  const expected=kind==='back'?'back20':'side10',positive=kind==='back'||kind==='side',correct=o.contacts.filter(e=>positive&&e.surface===expected&&Math.abs(e.t-.5)<=.04);
  cases.push({hybrid,kind,fps,diameter,contrast,weakRays:o.diagnostics.weakRays,acceptedWindows:o.diagnostics.acceptedWindows,trajectoryFrames:o.trajectory.filter(r=>r.xyz).length,guidedFrames:o.contactGuidedTrajectory.filter(r=>r.xyz).length,modelSeeds:o.contactModelSeeds,baselineTrajectoryFrames:baseline.trajectory.filter(r=>r.xyz).length,contacts:o.contacts.length,correct:correct.length,wrong:o.contacts.length-correct.length,acoustic:correct.filter(e=>e.acoustic).length,immConsistent:correct.filter(e=>e.immStatus==='consistent').length,baselineContacts:baseline.contacts.length,status:o.glassStatus});
 }
 const nullInput=synth('back',120,3,20,71,false),noPixels=runMultimodal(nullInput),audioOnly=runMultimodal({...nullInput,pixelWindows:[]});
 if(audioOnly.contacts.length||audioOnly.trajectory.some(r=>r.xyz)||audioOnly.scoreEligible)throw Error('audio-only fabricated contact');
 const strong=synth('back',120,3,20,71,true,true),matched=runMultimodal(strong),late=runMultimodal({...strong,audio:{...strong.audio,clockCertified:false}}),ambiguous=runMultimodal({...strong,audio:{...strong.audio,events:[...strong.audio.events,{...strong.audio.events[0],t:strong.audio.events[0].t+.002,readyAt:strong.audio.events[0].readyAt+.002}]}});
 if(!matched.contacts.some(e=>e.acoustic)||late.contacts.some(e=>e.acoustic)||ambiguous.contacts.some(e=>e.acoustic))throw Error('acoustic association control failed');
 const summary=Object.fromEntries([false,true].flatMap(h=>['back','side','inside','flight'].map(k=>{const r=cases.filter(x=>x.kind===k&&x.hybrid===h);return [(h?'hybrid_':'weak_')+k,{count:r.length,...Object.fromEntries(['weakRays','acceptedWindows','trajectoryFrames','guidedFrames','modelSeeds','baselineTrajectoryFrames','contacts','correct','wrong','acoustic','immConsistent','baselineContacts'].map(n=>[n,r.reduce((s,x)=>s+x[n],0)]))}];})));
 return {profile,summary,cases,controls:{noBallWeakRays:noPixels.diagnostics.weakRays,noBallContacts:noPixels.contacts.length,audioOnlyContacts:audioOnly.contacts.length,alignedSound:matched.contacts.filter(e=>e.acoustic).length,uncertifiedClock:late.contacts.filter(e=>e.acoustic).length,ambiguousSound:ambiguous.contacts.filter(e=>e.acoustic).length},limitations:['Synthetic grayscale Gaussian spots, original angular pixel scale, no real sensor PSF or compression.','Truth-informed local ROI and motion proposal bank; not autonomous full-frame detection.','Synthetic tone and known clock/mic positions, not classified glass sound.','Weak-only baseline has no primary rays; hybrid baseline has identical primary rays with weak recovery disabled. Tests connectivity, not production detector accuracy.','IMM and glass share evidence; no independent confirmation.','No real score or contact certification.']};
}
if(require.main===module)console.log(JSON.stringify(run(),null,2));
module.exports={run,synth};
