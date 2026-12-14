'use strict';
const fs=require('node:fs');
const {createRayFlightTracker,uniqueStereo}=require('../../engine/vision/ray-flight');
const {packets,sourceRows,configs,synthetic,originalConfig,testFps}=require('./virtual_four');
const {id}=require('../../research/optics-lab/asymmetric');
const norm=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]));
function evaluate(rows,c,amp,drop,peopleMode){
 const ps=packets(rows,c,amp,drop,peopleMode),result={frames:rows.length,sourceAvailable:rows.filter(r=>r.xyz).length,rawStereo:0,monoFrames:0,modes:{}};
 for(const [name,opts] of [['coast_only',{monoEnabled:false}],['mono',{monoEnabled:true}]]){
  const tr=createRayFlightTracker(opts),stats={stereo:0,mono:0,coast:0,unavailable:0,within25:0,monoWithin25:0,monoCompared:0,compared:0,depthSigmas:[],errors:[],ids:new Set(),hiddenOutputs:0,monoWindowCompared:0,monoWindowWithin25:0,monoWindowErrors:[]};
  for(let i=0;i<ps.length;i++){
   const f=ps[i],o=tr.step(f),p=rows[i].xyz;
   if(name==='mono'){result.rawStereo+=+!!uniqueStereo(f.rayEvidence);result.monoFrames+=+(f.rayEvidence.length===1);}
   if(!o.xyz){stats.unavailable++;continue;}
   stats[o.status]++;stats.ids.add(o.trackId);
   if(o.confirmed||o.identityCertified)throw Error('unsafe certified output');
   if(o.status==='mono'&&f.rayEvidence.length!==1)throw Error('no measured ray');
   if(!p){stats.hiddenOutputs++;continue;}
   const e=norm(o.xyz,p);stats.compared++;stats.within25+=+(e<=.25);stats.errors.push(e);
   if(o.status==='mono'){stats.monoCompared++;stats.monoWithin25+=+(e<=.25);stats.depthSigmas.push(o.depthSigma);}
   if(f.rayEvidence.length===1){stats.monoWindowCompared++;stats.monoWindowWithin25+=+(e<=.25);stats.monoWindowErrors.push(e);}
  }
  const median=a=>a.length?a.sort((a,b)=>a-b)[Math.floor(a.length/2)]:null;
  const {ids,errors,depthSigmas,monoWindowErrors,...s}=stats;result.modes[name]={...s,tracks:ids.size,medianError:median(errors),medianDepthSigma:median(depthSigmas),medianMonoWindowError:median(monoWindowErrors)};
 }
 return result;
}
function main(inp,out){
 const cases=[];
 // Smooth flight in one half, so one-camera blackout is controlled and
 // not confounded by side handover or a physical impact.
 for(const c of configs)for(const fps of testFps)for(const amp of [.5,1.5])for(const mask of ['none','one_80ms','both_80ms','one_160ms']){
  const rows=[];const truth=t=>[5+1.5*t,13+5*t,1.1+3*t-4.905*t*t];
  for(let i=0;i<=Math.floor(.5*fps);i++){const t=i/fps;rows.push({t,xyz:truth(t),prev:truth(t-.0005),next:truth(t+.0005),people:[]});}
  const drop=(r,j)=>mask!=='none'&&Math.abs(r.t-.25)<(mask==='one_160ms'?.08:.04)&&(mask==='both_80ms'||j%2===0);
  cases.push({config:id(c),fps,amp,mask,...evaluate(rows,c,amp,drop,'ideal')});
 }
 // Physical collision cases are diagnostic only. No mono estimate is
 // forwarded to contact candidates, and no contact score is inferred.
 const impacts=[];
 for(const kind of ['floor','net','wall_or_fence','flythrough'])for(const mask of ['none','one_80ms','both_80ms']){
  const rows=synthetic(kind,120),drop=(r,j)=>mask!=='none'&&Math.abs(r.t-.25)<.04&&(mask==='both_80ms'||j%2===0);
  impacts.push({kind,mask,...evaluate(rows,originalConfig,.5,drop,'ideal')});
 }
 const source=[];
 for(const s of JSON.parse(fs.readFileSync(inp)).filter(x=>x.variant==='moderate')){
  const rows=sourceRows(s);
  for(const c of configs)source.push({clip:s.id,config:id(c),...evaluate(rows,c,.5,()=>false,'historical')});
 }
 const report={cases,impacts,source,fullMatchPass:false,confirmedContacts:0,limitations:['Only geometry and deterministic noise, no rendered detector pixels.','Source replay errors relative to selected source hypotheses, not independently measured ball truth.','Coast and mono estimates are not stereo observations; never fed to contact or scoring.','Fixed assumed process and pixel noise; no empirical covariance calibration.']};
 fs.writeFileSync(out,JSON.stringify(report));console.log('RAY_FLIGHT_AB '+JSON.stringify(report));
}
if(require.main===module)main(...process.argv.slice(2));
