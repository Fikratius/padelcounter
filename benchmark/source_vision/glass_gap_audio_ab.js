'use strict';
const {bridge,audioFeatures,associateAudio}=require('./glass_gap_audio');
function run(){
 const rows=[];
 for(const fps of [60,120])for(const gap of [.08,.16,.24])for(const kind of ['glass','flight','interiorReversal']){
  const t0=.5,pos=t=>{const d=t-t0;return [5+.4*d,(kind==='interiorReversal'?17:19.9675)+(d<0||kind==='flight'?8:-5)*d,1.3+.5*d-4.905*d*d];};
  const make=times=>times.map(t=>({t,xyz:pos(t),sigma:.01,observed:true}));
  const pre=make(Array.from({length:8},(_,i)=>t0-gap/2-(7-i)/fps)),post=make(Array.from({length:8},(_,i)=>t0+gap/2+i/fps));
  const result=bridge(pre,post);
  if(kind==='glass'&&(!result||Math.abs(result.t-t0)>.001))throw Error('glass missed '+fps+' '+gap);
  if(kind!=='glass'&&result)throw Error('false contact '+kind);
  if(bridge(pre.map(r=>({...r,observed:false})),post))throw Error('predicted arc accepted');
  rows.push({fps,gap,kind,detected:!!result,sigma:result?.sigma??null});
 }
 const contact={t:.5,xyz:[5,19.9675,1.3],sigma:.03,timeSigma:.003},micXYZ=[5,10,.76],clockSigma=.003;
 const delay=Math.hypot(...contact.xyz.map((x,i)=>x-micXYZ[i]))/343,arrival=.5+delay;
 const hz=16000,samples=Array.from({length:320},(_,i)=>Math.sin(2*Math.PI*3200*i/hz)*Math.exp(-i/80));
 const f=audioFeatures(samples,hz);
 if(!(f.centroid>3000&&f.bandFractions[2]>.9))throw Error('spectral check failed');
 const a=associateAudio(contact,[{t:arrival,observed:true,features:f}],{micXYZ,clockSigma});
 if(!a||a.confirmed||a.glassClassVerified)throw Error('unsafe acoustic decision');
 if(associateAudio(contact,[{t:arrival+.2,observed:true}],{micXYZ,clockSigma}))throw Error('unrelated sound accepted');
 if(associateAudio(contact,[{t:arrival,observed:true},{t:arrival+.002,observed:true}],{micXYZ,clockSigma}))throw Error('ambiguous sounds accepted');
 return {rows,acoustic:{singleAligned:!!a,unrelatedRejected:true,ambiguousRejected:true,features:f,glassClassVerified:false},limitations:['Exact synthetic spatial samples with assumed sigma, not measured B0224 rays.','Nominal court surface layout only.','No competing tracklet-pair evaluation or real collision recall.','Synthetic tone validates feature extraction only, not glass vs racket or floor classification.','No changes to scoring or camera configuration.']};
}
if(require.main===module)console.log(JSON.stringify(run(),null,2));
module.exports={run};
