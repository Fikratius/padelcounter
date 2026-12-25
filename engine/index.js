'use strict';
const tracker=require('./vision/tracker');
const {createLiveRuntime}=require('./integration/live-runtime');
const {createRayFlightTracker}=require('./vision/ray-flight');
const {createIMMFlightTracker}=require('./vision/imm-flight');
const {fitGlassRays,scanGlassRays}=require('./vision/glass-ray-fit');
const {runMultimodal}=require('./integration/multimodal');
const match=require('./rally/match');
const optical=require('./integration/optical-replay');
const mht=require('./vision/mht-v2');
const adaptive=require('./vision/mht-adaptive');
const {replayVerifiedPoint}=require('./integration/mht-fip');
const {contactCandidates}=require('./vision/contact-candidates');
const {recoverSourceCandidates}=require('./vision/source-candidates');
const {clearanceEnvelope}=require('./vision/occlusion-envelope');
const {judgeRally}=require('./rally/fip-rally');
const {judgeService}=require('./rally/fip-service');
const {detectServeAttempts}=require('./vision/serve-detector');

// Canonical MHT frame: width x in [0,10], length y in [0,20], height z.
// Optical frame: signed length x, signed width y. Preserve source separation.
function packetCandidates(tracked,{cap=8}={}){
 if(!Number.isInteger(cap)||cap<1||cap>8)throw Error('invalid candidate cap');
 return tracked.map((f,frame)=>{
  const candidates=[],rays=f.rayEvidence??[];
  // Four physical cameras, at most eight retained rays per input frame.
  if(rays.length>8)return {t:f.t,frame,candidates,overflow:true};
  for(let i=0;i<rays.length;i++)for(let j=i+1;j<rays.length;j++){
   if(rays[i].side!==rays[j].side)continue;
   const q=tracker.triangulate([rays[i],rays[j]]);
   if(!q||Math.sign(q.position[0])!==rays[i].side)continue;
   const [x,y,z]=q.position;
   candidates.push({xyz:[y+5,x+10,z],sep:q.gap,score:.95-.2*q.gap/.12,smooth:2,cameras:q.cameras,sigma:q.sigma});
  }
  candidates.sort((a,b)=>a.sep-b.sep);
  return {t:f.t,frame,candidates:candidates.slice(0,cap),truncated:Math.max(0,candidates.length-cap)};
 });
}
function runSwoosh({frames=[],cameras=[],optics=null,initial=null,contextSamples=[],racketSamples=[],playerSamples=[],rallyActiveAt,sourceFrames=null,sourceDelay=0,mode='v2',verified=null,recover=false,occlusionQueries=[],rayContinuity=false,immContinuity=false,glassRayResearch=false,multimodalResearch=false}={}){
 if(!['v2','adaptive','rate-aware'].includes(mode))throw Error('unknown MHT mode');
 if(!(Number.isFinite(sourceDelay)&&sourceDelay>=0))throw Error('invalid source delay');
 // Unknown occlusion observations may not reach either referee.
 const clean=frames.map(f=>({...f,observations:f.observations.filter(o=>o.occlusion!=='unknown')}));
 const replay=optics?optical.makeOpticalReplay({frames:clean,cameras,optics,core:{...tracker,...match},initial,contextSamples,racketSamples,playerSamples,rallyActiveAt}):null;
 if(sourceFrames!==null&&!Array.isArray(sourceFrames))throw Error('invalid source frames');
 const input=sourceFrames??packetCandidates(replay?.tracked??[]);
 const delay=sourceFrames===null?0:sourceDelay;
 const factory=mode==='adaptive'?adaptive.createMHT:mode==='rate-aware'?mht.createRateAwareMHT:mht.createMHT;
 const gate=replayVerifiedPoint({...verified,frames:input},{trackerFactory:factory,sourceDelay:delay});
 const contacts=contactCandidates(gate.points);
 // Advisory trajectory only; never included in input, gate or contacts.
 const rayFlight=rayContinuity?(()=>{const r=createRayFlightTracker(typeof rayContinuity==='object'?rayContinuity:{});return (replay?.tracked??[]).map((f,frame)=>({...r.step(f),frame,readyAt:f.t}));})():null;
 const immFlight=immContinuity?(()=>{const r=createIMMFlightTracker(typeof immContinuity==='object'?immContinuity:{});return (replay?.tracked??[]).map((f,frame)=>{
  const near=racketSamples.filter(p=>p.observed===true&&p.playerId!=null&&Number.isFinite(p.t)&&p.t<=f.t&&f.t-p.t<=.025&&p.sigma>0&&p.sigma<=.1&&Array.isArray(p.position)&&p.position.length===3&&p.position.every(Number.isFinite));
  const ids=new Set(near.map(p=>p.playerId));const p=ids.size===1?near.sort((a,b)=>b.t-a.t)[0]:null;
  const racketContext=p?{t:p.t,xyz:[p.position[1]+5,p.position[0]+10,p.position[2]],observed:true}:null;
  return {...r.step({...f,racketContext}),frame,readyAt:f.t};
 });})():null;
 const glassRay=glassRayResearch?scanGlassRays(replay?.tracked??[],typeof glassRayResearch==='object'?glassRayResearch:{}):null;
 const multimodal=multimodalResearch?runMultimodal({...(typeof multimodalResearch==='object'?multimodalResearch:{}),frames:replay?.tracked??[],cameras}):null;
 const recovery=recover?recoverSourceCandidates(input):null;
 const occlusion=occlusionQueries.map(q=>clearanceEnvelope(q.camera,q.ball,q.t,q.samples,q.options));
 return {replay,...(rayContinuity?{rayFlight}:{}),...(immContinuity?{immFlight}:{}),...(glassRayResearch?{glassRay}:{}),...(multimodalResearch?{multimodal}:{}),source:sourceFrames===null?'virtual_packets':'external_source_candidates',mode,frameCount:input.length,mht:gate.points,stats:gate.stats,contacts,recovery,occlusion,fip:gate.decision,acceptedWitnesses:gate.accepted,sourceDelay:delay};
}
function unifiedStateAt(result,t){
 return {mht:result.mht.filter(p=>p.readyAt<=t).at(-1)??null,contacts:result.contacts.filter(p=>p.readyAt<=t),count:result.mht.filter(p=>p.readyAt<=t).length};
}
module.exports={createOpticalSession:require('./integration/optical-session').createOpticalSession,
 simulateOpticalFrames:require('./vision/optical-fixture').frames,createLiveRuntime,runMultimodal,fitGlassRays,scanGlassRays,createIMMFlightTracker,createRayFlightTracker,...tracker,...match,...optical,runSwoosh,unifiedStateAt,packetCandidates,judgeRally,judgeService,detectServeAttempts,clearanceEnvelope,recoverSourceCandidates,contactCandidates,createMHT:mht.createMHT};
