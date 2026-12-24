'use strict';
const fs=require('node:fs');const path=require('node:path');
const {buildDevice}=require('./replay');const {createContinuousMHT}=require('../../engine/vision/neural-physical-mht');
function selectionContinuity(selections,maxGap=.10){
 const runs=[];let run=null;
 for(const q of selections){if(!q.observed)continue;if(!run||q.t-run.end>maxGap+1e-9||q.t<=run.end){run={start:q.t,end:q.t,n:0};runs.push(run);}run.end=q.t;run.n++;}
 return {runs:runs.length,longestSeconds:Math.max(0,...runs.map(r=>r.end-r.start)),supportedRuns:runs.filter(r=>r.n>=5).length,scoreEligible:false};
}
function selectionAgreement(a,b){
 const index=new Map(a.filter(q=>q.observed).map(q=>[q.t,new Set(q.observationIds)]));let shared=0,exact=0,overlap=0;
 for(const q of b){if(!q.observed||!index.has(q.t))continue;shared++;const ids=index.get(q.t);const common=q.observationIds.filter(id=>ids.has(id)).length;overlap+=+(common>0);exact+=+(common===ids.size&&common===q.observationIds.length);}
 return {shared,exact,overlap,scoreEligible:false};
}
function audit(video,clocks,frames,calibration,seedWindow=.10,gateMode="global"){
 const {device,stats}=buildDevice(video,clocks,{frames,fps:video.fps,mount:video.mount},0,[],calibration);
 const tracker=createContinuousMHT({mountSide:video.mount,mountGap:.015,mountDepth:.06,lag:.5,retainStereoSeeds:true,seedWindow,courtTopology:true,rapidSurfaceTransitions:true});
 const recovery=process.env.SWOOSH_RECOVERY_SHADOW==='1'?require('../../engine/integration/recovery-lane').createRecoveryLane():null;
 const {gate}=require('./adaptive-ray-gate');const history=[];let rescued=0,forecastFrames=0,admitted=0;
 const selections=[];const counts={frames:0,selected:0,mono:0,competing:0,competingSelected:0,alternativeSelected:0,revisions:0,observedSelected:0};
 for(const f of device.frames){if(f.readyAt>device.end)break;const g=['adaptive','acquisition'].includes(gateMode)?gate(f.candidates,f.t,history,{acquire:gateMode==='acquisition'}):{kept:gateMode==='standard'?f.candidates.filter(r=>r.probability>=.5):f.candidates,rescued:0,forecast:false};rescued+=g.rescued;forecastFrames+=+g.forecast;admitted+=g.kept.length;const result=tracker.push([{...f,candidates:g.kept}]),q=result.rows[0];if(q?.selected?.observed){history.push({...q.selected,t:f.t});if(history.length>2)history.shift();}if(recovery)recovery.push(f,q??{});counts.revisions+=result.revisions.length;counts.observedSelected+=+!!q?.selected?.observed;if(q?.selected)selections.push({t:f.t,observationIds:q.selected.observationIds,observed:q.selected.observed});counts.frames++;const competing=new Set(f.candidates.map(r=>r.camera)).size<f.candidates.length;counts.competing+=+competing;counts.selected+=+!!q?.selected;counts.competingSelected+=+(competing&&!!q?.selected);counts.mono+=+(q?.selected?.observationIds?.length===1);counts.alternativeSelected+=+!!q?.selected?.observationIds?.some(id=>id.split('/').length>2);}
 return {counts,stats,seedWindow,gateMode,gateStats:{rescued,forecastFrames,admitted},selections,continuity:selectionContinuity(selections),...(recovery?{recovery:recovery.report()}:{}),scoreEligible:false};
}
if(require.main===module){const [pixels,source,calibration,out]=process.argv.slice(2);const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));const video=read(path.join(pixels,'video.json')),clocks=read(path.join(pixels,'clock.json')),frames=read(source).frames,cal=read(calibration);const top1=frames.map(row=>row.map(points=>points.slice(0,1)));fs.writeFileSync(out,JSON.stringify({top1:audit(video,clocks,top1,cal),top3:audit(video,clocks,frames,cal),seedSweep:[.15,.20,.25].map(w=>audit(video,clocks,frames,cal,w)),independentGroundTruth:false,scoreEligible:false},null,2));}
module.exports={audit,selectionContinuity,selectionAgreement};
