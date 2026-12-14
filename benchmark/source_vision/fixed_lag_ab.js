'use strict';
const {generate,evaluate}=require('./depth_mixture_ab');
const {smoothFixedLag}=require('../../engine/vision/fixed-lag');
const profile=require('./original-profile.json');
const norm=a=>Math.hypot(...a);
function run(){
 const rows=[],controls=[];
 for(const kind of ['flight','floor','back','net','inside'])for(const fps of [60,120])for(const drop of [.24,.40])for(const noise of [.15,.5])for(const seed of [71,931]){
  const x=generate({kind,fps,drop,noise,seed}),o=smoothFixedLag(x.frames),base=evaluate(x,true);
  const target=o.positions.filter(p=>p.t>=x.start-1e-8&&p.t<x.end-1e-8);
  const correct=target.filter(p=>norm(p.xyz.map((v,j)=>v-x.truth[Math.round(p.t*fps)][j]))<=.25).length;
  const expected=({floor:'floor',back:'glass',net:'net'})[kind];
  const truth=kind==='floor'?[5+.35*.32,12.4+2*.32,.0325]:kind==='back'?[5,19.9675,1.3]:kind==='net'?[5.06,10.0325,.76]:null;
  const matched=o.contacts.filter(c=>c.kind===expected&&Math.abs(c.t-.32)<=.025&&norm(c.xyz.map((v,j)=>v-truth[j]))<=.25).length;
  if(o.positions.some(p=>p.confirmed||p.observed||p.scoreEligible||p.readyAt<p.t||p.readyAt-p.t>.5+1e-8)||o.contacts.some(c=>c.confirmed||c.scoreEligible||c.readyAt<c.t))throw Error('unsafe refinement');
  const end=x.frames.findIndex(f=>f.t>=x.end);
  const prefix=smoothFixedLag(x.frames.slice(0,end));
  if(prefix.positions.length||prefix.contacts.length)throw Error('revisions before stereo return');
  rows.push({kind,fps,drop,noise,seed,baseCorrect:base.correct,baseWrong:base.wrong,baseCovered:base.covered,refined:target.length,correct,wrong:target.length-correct,matched,falseContacts:o.contacts.length-matched,windows:o.windows,status:o.status,maxLatency:Math.max(0,...target.map(p=>p.readyAt-p.t))});
 }
 for(const fps of [60,120]){
  const x=generate({fps,drop:.40,blank:true}),o=smoothFixedLag(x.frames);
  const mono=generate({fps,drop:.40}),noReturn=smoothFixedLag(mono.frames.filter(f=>f.t<mono.end));
  const delayed=smoothFixedLag(mono.frames.map(f=>({...f,readyAt:f.t+.3})));
  if(o.positions.length||o.contacts.length||noReturn.positions.length||noReturn.contacts.length||delayed.positions.length||delayed.contacts.length)throw Error('unsupported revision');
  controls.push({fps,blank:o.status,noReturn:noReturn.status,delayed:delayed.status});
 }
 const summary=Object.fromEntries(['flight','floor','back','net','inside'].map(k=>{const r=rows.filter(x=>x.kind===k);return [k,{count:r.length,...Object.fromEntries(['baseCorrect','baseWrong','baseCovered','refined','correct','wrong','matched','falseContacts'].map(f=>[f,r.reduce((s,x)=>s+x[f],0)])),maxLatency:Math.max(...r.map(x=>x.maxLatency)),status:r.reduce((s,x)=>{for(const [k,v] of Object.entries(x.status))s[k]=(s[k]??0)+v;return s},{})}];}));
 return {profile,summary,rows,controls,checks:{noPrematureRevision:true,noScoring:true,availabilityBound:true},limitations:['Synthetic primary rays from nominal original camera geometry with strict image FOV; no physical B0224 video.','Batch weighted ray refit conditioned on earlier and returning pairs, not a backward ancestry pass over IMM states.','One impact at most; same half and fixed camera origins.','Net scenario is an idealized rebound from net, not all net contacts.','No independent real match labels or score.']};
}
if(require.main===module)console.log(JSON.stringify(run(),null,2));
module.exports={run};
