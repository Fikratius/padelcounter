#!/usr/bin/env node
'use strict';
// Reproduce the Panasonic optical net-detector benchmark using the archived
// SWOOSH/padelvic-pilot inputs. No source video or ground-truth labels are
// passed into the detector. Run from a checkout of this branch:
// node benchmark/panasonic-net-replay.js /path/to/archived/SWOOSH/research/padelvic-pilot output.json
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const {triangulate,createTracker}=require('../engine/vision/tracker.js');
const {trackOpticalFrames,fuseOpticalGaps,detectNetLossCandidates,detectNetReversalCandidates}=require('../engine/integration/optical-replay.js');
if(!process.argv[2])throw Error('Provide the archive research/padelvic-pilot directory');
const root=path.resolve(process.argv[2]),output=path.resolve(process.argv[3]||'panasonic-net-replay-output.json');
process.chdir(root);
const {ctx}=require(path.join(root,'packets-real10.js'));
const old=fs.readFileSync('SWOOSH-PadelVic-real-match.html','utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
const core=fs.readFileSync('real11/core.js','utf8');
vm.runInContext(old.slice(old.indexOf('function refereeObservationOnly('),old.indexOf('const clearReplay=')).replace('context.nativeTrack??reconstruction','context.pairStereo11??context.nativeTrack??reconstruction')+core+fs.readFileSync('real14/layout.js','utf8')+core.slice(core.indexOf('function packets11')).replace('packets11(data,r,baseline=.12)','packets14(data,r,baseline=.12,yaw=25)').replace('makeSwoosh11(baseline)','makeSwoosh14(baseline,yaw)'),ctx);
vm.runInContext(`let abTan=TANH; ${vm.runInContext('project.toString()',ctx).replaceAll('TANH','abTan')} ${vm.runInContext('normaliseObservation.toString()',ctx).replaceAll('TANH','abTan')}`,ctx);
const project=vm.runInContext('packets14',ctx),judge=vm.runInContext('judgeSwoosh11',ctx),stereoFn=vm.runInContext('stereo11',ctx),rallyFn=vm.runInContext('rallyPhaseBefore9',ctx),ray=vm.runInContext('normaliseObservation',ctx);
const rows=require(path.join(root,'real12/replay.json')).rows.filter(r=>r.modes['0.12'].tested);
const positions=require(path.join(root,'real12/positions.json'));
const movies=['track1.json','bulk/track.json','real10/full/track-54.json'].map(p=>require(path.join(root,p)));
const reference=require(path.join(root,'real10/reference.json'));
const result=[];
for(const [yaw,fov] of [[25,110],[14,150]]){
 vm.runInContext(`abTan=Math.tan(${fov/2}*RAD)`,ctx);
 for(const r of rows){
  const m=movies[r.id<=2?0:r.id<=20?1:2];
  const p=project({tracks:m.tracks,positions},r,.12,yaw),legacy=judge(p.frames,p.cams),stereo=stereoFn(p.frames,p.cams);
  const tracked=trackOpticalFrames(p.frames,p.cams,{triangulate,createTracker,ray}),fused=fuseOpticalGaps(tracked);
  const rallyActiveAt=t=>rallyFn(stereo,t);
  const candidates=detectNetLossCandidates(tracked,fused,{rallyActiveAt}),forced=detectNetLossCandidates(tracked,fused,{rallyActiveAt:()=>true});
  const reversal=detectNetReversalCandidates(tracked,{rallyActiveAt}),reversalForced=detectNetReversalCandidates(tracked,{rallyActiveAt:()=>true});
  result.push({yaw,fov,id:r.id,frames:p.frames.length,legacy3D:legacy.twoViewFrames,legacyDecision:legacy.decision,accepted:tracked.filter(x=>x.observed).length,activeFrames:tracked.filter(x=>x.observed&&rallyActiveAt(x.t)).length,fused:fused.length,candidates,forced,reversal,reversalForced,reference:reference[r.id]??null});
 }
}
fs.writeFileSync(output,JSON.stringify(result,null,2)+'\n');
for(const yaw of [25,14]){
 const a=result.filter(x=>x.yaw===yaw);
 console.log(JSON.stringify({yaw,clips:a.length,legacy3D:a.reduce((s,x)=>s+x.legacy3D,0),accepted:a.reduce((s,x)=>s+x.accepted,0),activeFrames:a.reduce((s,x)=>s+x.activeFrames,0),netCandidates:a.flatMap(x=>x.candidates),reversalCandidates:a.flatMap(x=>x.reversal)},null,2));
}
