#!/usr/bin/env node
// Run from the branch checkout: node benchmark/panasonic-fusion-replay.js ARCHIVE_PILOT PLAYER_CSV OUTPUT
// ARCHIVE_PILOT is the archived SWOOSH/research/padelvic-pilot directory.
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const coreV2=require('../engine/vision/tracker.js');
const {makeOpticalReplay,trackOpticalFrames}=require('../engine/integration/optical-replay.js');
const {recoverSourceCandidates}=require('../engine/vision/source-candidates.js');
if(process.argv.length<5)throw Error('Provide archive directory, player CSV and output path');
const root=path.resolve(process.argv[2]),csvPath=path.resolve(process.argv[3]),output=path.resolve(process.argv[4]);
process.chdir(root);
const {ctx}=require(path.join(root,'packets-real10.js'));
const old=fs.readFileSync('SWOOSH-PadelVic-real-match.html','utf8').match(/<script>([\s\S]*?)<\/script>/)[1],core=fs.readFileSync('real11/core.js','utf8');
vm.runInContext(old.slice(old.indexOf('function refereeObservationOnly('),old.indexOf('const clearReplay=')).replace('context.nativeTrack??reconstruction','context.pairStereo11??context.nativeTrack??reconstruction')+core+fs.readFileSync('real14/layout.js','utf8')+core.slice(core.indexOf('function packets11')).replace('packets11(data,r,baseline=.12)','packets14(data,r,baseline=.12,yaw=25)').replace('makeSwoosh11(baseline)','makeSwoosh14(baseline,yaw)'),ctx);
vm.runInContext(`let abTan=TANH; ${vm.runInContext('project.toString()',ctx).replaceAll('TANH','abTan')} ${vm.runInContext('normaliseObservation.toString()',ctx).replaceAll('TANH','abTan')}`,ctx);
const project=vm.runInContext('packets14',ctx),judge=vm.runInContext('judgeSwoosh11',ctx),stereoFn=vm.runInContext('stereo11',ctx),rallyFn=vm.runInContext('rallyPhaseBefore9',ctx),ray=vm.runInContext('normaliseObservation',ctx);
const rows=require(path.join(root,'real12/replay.json')).rows.filter(r=>r.modes['0.12'].tested),positions=require(path.join(root,'real12/positions.json')),movies=['track1.json','bulk/track.json','real10/full/track-54.json'].map(p=>require(path.join(root,p))),ref=require(path.join(root,'real10/reference.json'));
const groups=new Map();
for(const line of fs.readFileSync(csvPath,'utf8').trim().split(/\r?\n/).slice(1)){
 const r=line.split(','),s={clipId:+r[0],t:+r[2],source:r[3],players:['far1','far2','near1','near2'].map((id,i)=>({id,position:[+r[4+2*i],+r[5+2*i]]}))};
 if(!groups.has(s.clipId))groups.set(s.clipId,[]);groups.get(s.clipId).push(s);
}
const validPlayers=f=>{const p=positions[f];return !!p&&p.length>=16&&p.slice(8,16).every(Number.isFinite)};
const configurations=[];
for(const [yaw,fov] of [[25,110],[14,150]]){
 vm.runInContext(`abTan=Math.tan(${fov/2}*RAD)`,ctx);
 const entries=[];
 for(const r of rows){
  const m=movies[r.id<=2?0:r.id<=20?1:2],p=project({tracks:m.tracks,positions},r,.12,yaw),stereo=stereoFn(p.frames,p.cams),rallyActiveAt=t=>rallyFn(stereo,t);
  const replay=makeOpticalReplay({frames:p.frames,cameras:p.cams,optics:{judge,stereo:stereoFn,ray},core:coreV2,rallyActiveAt,playerSamples:(groups.get(r.id)??[]).filter(s=>s.source==='detected')});
  const reference=ref[r.id]??null;
  const entry={id:r.id,frames:p.frames.length,source:p.source,visible:p.any,stereoPackets:p.both,legacy3D:replay.legacy.twoViewFrames,legacy:replay.legacy.decision,accepted:replay.tracked.filter(x=>x.observed).length,active:replay.tracked.filter(x=>x.observed&&rallyActiveAt(x.t)).length,fused:replay.fused.length,net:replay.netCandidates,reversal:replay.netReversalCandidates,motion:replay.playerMotion,game:replay.gameContext,serveCandidates:replay.contextual,racketContacts:replay.racketContacts,confirmedMatchEvents:replay.events,reference};
  if(reference?.winner){
   const t=reference.t,near=x=>Math.abs(x.t-t)<=.5+1e-8,source=m.tracks.filter(x=>x.frame>=r.startframe&&x.frame<=r.endframe&&near(x));
   entry.diagnosis={clipStart:r.startframe/50,clipEnd:r.endframe/50,sourceFrames:source.length,sourceWithPlayers:source.filter(x=>validPlayers(x.frame)).length,windowPackets:p.frames.filter(near).length,visible:p.frames.filter(x=>near(x)&&x.observations.length).length,stereo:p.frames.filter(x=>near(x)&&x.observations.length===2).length,accepted:replay.tracked.filter(x=>near(x)&&x.observed).length};
  }
  entries.push(entry);
 }
 configurations.push({yaw,fov,entries});
}
vm.runInContext('abTan=Math.tan(75*RAD)',ctx);
const recovery=[];
for(const id of [10,12,17,20]){
 const raw=require(path.join(root,`real13/stereo-${id}.json`)),frames=Object.entries(raw.obs).map(([k,candidates])=>({frame:+k,t:+k/50,candidates})).sort((a,b)=>a.t-b.t);
 const rec=recoverSourceCandidates(frames),tracks=rec.selected,bounds={startframe:frames[0].frame,endframe:frames.at(-1).frame,rate:50};
 // Never pass these unvalidated source hypotheses into the referee.
 const p=project({tracks,positions},bounds,.12,14),tracked=trackOpticalFrames(p.frames,p.cams,{...coreV2,ray});
 const t=ref[id].t,near=tracks.filter(x=>Math.abs(x.t-t)<=.5+1e-8),nearPackets=p.frames.filter(x=>Math.abs(x.t-t)<=.5+1e-8);
 const diagnostic=project({tracks:near,positions},{startframe:Math.round((t-.5)*50),endframe:Math.round((t+.5)*50),rate:50},.12,14);
 recovery.push({id,rawFrames:frames.length,selected:tracks.length,rejected:rec.rejected,nearSelected:near.length,nearWithPlayers:near.filter(x=>validPlayers(x.frame)).length,nearVisible:nearPackets.filter(x=>x.observations.length).length,nearStereo:nearPackets.filter(x=>x.observations.length===2).length,nearAccepted:tracked.filter(x=>x.observed&&Math.abs(x.t-t)<=.5+1e-8).length,geometryAny:diagnostic.optAny,geometryBoth:diagnostic.optBoth,selectedNear:near,confirmedPoints:0});
}
fs.writeFileSync(output,JSON.stringify({configurations,recovery},null,2)+'\n');
console.log(output);
