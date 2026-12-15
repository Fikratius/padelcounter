'use strict';
// Reference-blind direct-ray component replay with four diagnostic
// input modes. No MHT or graph, no synthetic observations in source gaps.
const fs=require('node:fs'),z=require('node:zlib'),rl=require('node:readline'),{performance}=require('node:perf_hooks');
const {optics,projectFrame}=require('./optical_recovery_full');
const {camerasForMount}=require('../../engine/vision/observability');
const {uniqueStereo}=require('../../engine/vision/ray-flight');
const {createRallySegmentation}=require('../../engine/integration/rally-segmentation');
const {createPointEnding}=require('../../engine/integration/point-ending');
const {createTerminalBounceCues}=require('../../engine/vision/terminal-bounce-cues');
const {createMixedBounceCues}=require('../../engine/vision/mixed-bounce-fit');
const {createAutomaticScoreFlow}=require('../../engine/integration/automatic-score-flow');
const {createLiveServeCues}=require('../../engine/integration/live-serve-cues');
const {createNetMotionProposal}=require('../../engine/vision/net-motion-proposal');
async function* records(p){for await(const s of rl.createInterface({input:fs.createReadStream(p).pipe(z.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
const norm=a=>Math.hypot(...a),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),sub=(a,b)=>a.map((x,i)=>x-b[i]),mul=(a,k)=>a.map(x=>x*k);
function pairAudit(rs){
 if(rs.length!==2)return null;
 const [a,b]=rs,u=mul(a.direction,1/norm(a.direction)),v=mul(b.direction,1/norm(b.direction)),w=sub(a.origin,b.origin),c=dot(u,v),den=1-c*c;
 if(den<=1e-12)return {reason:'parallel'};
 const s=(c*dot(v,w)-dot(u,w))/den,t=(dot(v,w)-c*dot(u,w))/den;
 const p=a.origin.map((x,i)=>x+s*u[i]),q=b.origin.map((x,i)=>x+t*v[i]),g=norm(sub(p,q)),sigma=Math.hypot(s*a.angularSigma,t*b.angularSigma,g/2)/Math.sqrt(den),xyz=[(p[1]+q[1])/2+5,(p[0]+q[0])/2+10,(p[2]+q[2])/2];
 return {sigma,angle:Math.sqrt(den),gap:g,xyz,reason:s<=0||t<=0?'negative_depth':den<.015**2?'angle':g>.12?'ray_gap':sigma>.35?'depth_uncertainty':uniqueStereo(rs)?'accepted':'court_or_side'};
}
const mk=()=>({seg:createRallySegmentation({playerMaxGap:.65}),end:createPointEnding({mode:'proposal'}),bounce:createTerminalBounceCues(),mixed:createMixedBounceCues(),auto:createAutomaticScoreFlow({monoNetDrop:true,doubleBounceScore:true}),serve:createLiveServeCues(),net:createNetMotionProposal(),counts:{source:0,rays:0,mono:0,pair:0,stereo:0,stereo15cm:0,stereo25cm:0},reasons:{},run:0,run5:0,longest:0,seconds:[],selectedTimes:[],contactTimes:[],last:null});
function closeRun(m){if(m.run>=5)m.run5+=m.run;m.longest=Math.max(m.longest,m.run);m.run=0;}
async function main(archive,players,out,modeFilter,delayArg){
 const delay=delayArg===undefined?.35:Number(delayArg);
 if(!Number.isFinite(delay)||delay<.35||delay>5)throw Error('invalid diagnostic playout delay');
 const api=optics(),cs=api.makeSwoosh14(.12,25).map(c=>({...c,position:api.V(.015+(c.s===1?.06:0),c.position.y,c.position.z)})),rig=camerasForMount(1);
 const ids={'П1':'1:0','П2':'1:1','Л1':'-1:0','Л2':'-1:1'},ps=[];
 for await(const p of records(players))ps.push({t:p.t,readyAt:p.t+.1,valid:p.players.length===4&&p.players.filter(q=>q.side===-1).length===2,players:p.players.map(q=>({xy:q.xy,side:q.side,observed:q.observed,trackletId:q.trackletId}))});
 const modes=['nominal','unoccluded','exact_bearings','source_coordinate_control'];
 const requested=modeFilter?modeFilter.split(','):modes;
 if(!requested.length||requested.some(k=>!modes.includes(k)))throw Error('invalid lane filter');
 const lanes=Object.fromEntries(requested.map(k=>[k,mk()]));
 // Exact bearings still use the same camera baseline but skip FOV, mesh
 // and quantization. Source-coordinate control uses a deliberately tiny
 // uncertainty and wide diagnostic baseline: NOT a device configuration.
 const sourceGaps={},audit=[],started=performance.now();let j=-1,n=0,previous=null;
 for await(const r of records(archive+'/source-and-virtual.jsonl.gz')){
  const t=r.t,watermark=t+delay;if(r.frame!==n++)throw Error('clock');
  while(j+1<ps.length&&ps[j+1].t<=t+1e-8)j++;
  const p=r.modes?.['rate-aware']?.source?.p,people=ps[j]??null,ready=p?Math.max(t+.1,p.readyAt??t):t;
  const usable=p&&ready<=watermark+1e-8,xyz=usable?p.xyz:null;
  if(xyz){if(previous){const dt=t-previous.t,k=dt<=.021?'20ms':dt<=.061?'40–60ms':dt<=.121?'80–120ms':dt<=.501?'140–500ms':'>500ms';sourceGaps[k]=(sourceGaps[k]??0)+1;}previous={t,xyz};}
  const proj=xyz?projectFrame(api,cs,xyz,people,t):null;
  const exact=wide=>xyz?rig.filter(c=>c.side===Math.sign(xyz[1]-10)).map(c=>{const origin=wide?[c.o[0],Math.sign(c.o[1])*1.5,c.o[2]]:c.o;return {camera:c.id,side:c.side,origin,direction:[xyz[1]-10-origin[0],xyz[0]-5-origin[1],xyz[2]-origin[2]],angularSigma:wide?.00001:.0005,provenance:'input_ray'};}):[];
  const inputs={nominal:proj?.qualified??[],unoccluded:proj?.ideal??[],exact_bearings:exact(false),source_coordinate_control:exact(true)};
  const record={t,source:!!p,available:!!xyz,lanes:{}};
  for(const [name,m] of Object.entries(lanes)){
   const candidates=inputs[name].map(q=>({...q,camera:ids[q.camera]??q.camera,observationId:r.frame+'/'+(ids[q.camera]??q.camera),readyAt:ready})),f={t,readyAt:watermark,candidates,players:people};
   const pair=pairAudit(candidates),st=uniqueStereo(candidates);
   m.counts.source+=+!!xyz;m.counts.rays+=+!!candidates.length;m.counts.mono+=+(candidates.length===1);m.counts.pair+=+(candidates.length===2);m.counts.stereo+=+!!st;m.counts.stereo15cm+=+(!!st&&st.sigma<=.15);m.counts.stereo25cm+=+(!!st&&st.sigma<=.25);
   if(pair)m.reasons[pair.reason]=(m.reasons[pair.reason]??0)+1;
   if(st){m.run++;m.selectedTimes.push(t);}else closeRun(m);
   const endingCue=m.end.push(f),b1=m.bounce.push(f),b2=m.mixed.push(f),bounceCue=b1??b2,serveCue=m.serve.push(f),netCue=m.net.push(f);
   const boundaries=m.seg.push({...f,endingCue,bounceCue,serveCue});
   const e=m.auto.push({...f,bounceCue},boundaries);
   if(e&&e.kind!=='review')m.seg.acceptOutcome(e);
   record.lanes[name]={rays:candidates.length,stereo:!!st,sigma:pair?.sigma??null,pairReason:pair?.reason??null};
  }
  if(p)audit.push(record);
  if(n%50000===0)console.log(n,'elapsed',((performance.now()-started)/1000).toFixed(1),Object.fromEntries(Object.entries(lanes).map(([k,m])=>[k,m.auto.report().counts.estimates])));
 }
 const result={frames:n,playoutDelay:delay,sourceGaps,lanes:{}};
 for(const [k,m] of Object.entries(lanes)){closeRun(m);result.lanes[k]={counts:m.counts,reasons:m.reasons,longestStereoRun:m.longest,stereoFramesInRuns5:m.run5,seg:m.seg.report(),auto:m.auto.report(),bounce:m.bounce.report(),mixed:m.mixed.report(),net:m.net.report(),serve:m.serve.report()};}
 // Grade only after inference. Reference timestamps do not seed detectors.
 const ref=require('./reference_inventory.json').rows.filter(q=>q.outcome);
 result.focus=ref.map(q=>{const t=q.outcome.terminalTime,rs=audit.filter(r=>Math.abs(r.t-t)<=.75);return {id:q.id,t,referenceWinner:q.outcome.winnerSide,source:rs.length,available:rs.filter(r=>r.available).length,lanes:Object.fromEntries(Object.keys(lanes).map(k=>[k,{rays:rs.filter(r=>r.lanes[k].rays).length,pair:rs.filter(r=>r.lanes[k].rays===2).length,stereo:rs.filter(r=>r.lanes[k].stereo).length,net:result.lanes[k].net.events.filter(e=>Math.abs(e.t-t)<=1),outcomes:result.lanes[k].auto.decisions.filter(e=>Math.abs(e.t-t)<=1)}]))};});
 result.elapsedSeconds=(performance.now()-started)/1000;
 result.limitations=['No MHT/graph, direct component A/B only. Source is imperfect archive, not truth. No observations inserted in missing frames.','Unoccluded removes player/size gate but still includes net and FOV. Exact bearings ignore visibility and quantization, retain baseline and nominal angular uncertainty.','Wide baseline/tiny uncertainty is a diagnostic control only, not a proposed hardware change.','Physical sides are conditional, no verified score or complete independent reference.'];
 fs.writeFileSync(out,JSON.stringify(result,null,2));
 console.log(JSON.stringify({frames:n,sourceGaps,elapsed:result.elapsedSeconds,lanes:Object.fromEntries(Object.entries(result.lanes).map(([k,m])=>[k,{counts:m.counts,reasons:m.reasons,run5:m.stereoFramesInRuns5,longest:m.longestStereoRun,auto:m.auto.counts,bounce:m.bounce.counts,mixed:m.mixed.counts,net:m.net.counts}])),focus:result.focus.map(q=>({id:q.id,source:q.source,lanes:Object.fromEntries(Object.entries(q.lanes).map(([k,v])=>[k,{rays:v.rays,pair:v.pair,stereo:v.stereo,net:v.net.length,outcomes:v.outcomes.length}]))}))}));
}
main(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
