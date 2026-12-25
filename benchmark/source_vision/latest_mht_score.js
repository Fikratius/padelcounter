'use strict';
// Latest bounded replay of the archived virtual rays. Source reference
// outcomes are applied ONLY after tracking. No optical witness is fabricated.
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),readline=require('node:readline');
const {optics,projectFrame}=require('./optical_recovery_full');
const {camerasForMount}=require('../../engine/vision/observability');
const {createContinuousMHT}=require('../../engine/vision/neural-physical-mht');
const {createNetBridgeAudit}=require('../../engine/vision/net-blind-zone-bridge');
const {reconstruct,collect}=require('../../engine/vision/event-history');
const {createEventTimeline,replayMatchTimeline}=require('../../engine/integration/match-intelligence');
const {createMatchHistory}=require('../../engine/integration/match-history');
const {replayPersistentGameState}=require('../../engine/integration/persistent-game-state');
const {joinHypotheses}=require('../../engine/integration/joint-ball-game');
const {createRallySegmentation}=require('../../engine/integration/rally-segmentation');
const {createPlayerIdentity}=require('../../engine/vision/player-identity');
const {Readable}=require('node:stream'),{pipeline}=require('node:stream/promises');
const {createSourceAudit}=require('../../engine/integration/contact-verification');
const {judgeRally}=require('../../engine/rally/fip-rally');
const {validateReference}=require('./reference_gate');
const reference=require('./reference_inventory.json');
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
async function* records(p){for await(const s of readline.createInterface({input:fs.createReadStream(p).pipe(zlib.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
function geometry(api,cs,nominal){
 const ids=new Map();
 for(const c of cs){
  const o=[c.position.x,c.position.y,c.position.z],f=[c.forward.x,c.forward.y,c.forward.z],r=[c.right.x,c.right.y,c.right.z];
  const q=nominal.find(k=>k.side===c.s&&[[o,k.o],[f,k.f],[r,k.r]].every(([a,b])=>Math.hypot(...a.map((v,i)=>v-b[i]))<1e-6));
  if(!q||[...ids.values()].includes(q.id))throw Error('original geometry mismatch');ids.set(c.id,q.id);
 }
 if(ids.size!==4||api.W!==1280||api.H!==800)throw Error('invalid camera geometry');return ids;
}
async function replay(archive,players,out,jointInputFile=null,verifiedTimelineFile=null){
 // Optional diagnostic only. No fitted sample ever enters the tracker or referee.
 const flightGaps=process.env.SWOOSH_FLIGHT_GAP_AUDIT==='1'?require('./flight_gap_audit').createGapAudit():null;
 const supportAggregation=process.env.SWOOSH_EVENT_SUPPORT==='1';
 const {aggregate}=require('../../engine/vision/event-support');
 const rapidSurfaceTransitions=process.env.SWOOSH_RAPID_SURFACES==='1',courtTopology=process.env.SWOOSH_COURT_TOPOLOGY==='1',advancedPhysics=process.env.SWOOSH_ADVANCED_PHYSICS==='1';
 const racketSigmaMultiplier=process.env.SWOOSH_RACKET_UNCERTAINTY==='1'?1:0,racketDiagnostics={evaluated:0,rejected:0};
 const sourcePriorWeight=Number(process.env.SWOOSH_SOURCE_PRIOR_WEIGHT??0);if(!Number.isFinite(sourcePriorWeight)||sourcePriorWeight<0||sourcePriorWeight>1)throw Error("invalid source prior weight");let sourcePriorUses=0,sourcePriorFrames=0,alternativeFrames=0,alternativeRayFrames=0,multipleRayGroups=0;const useAlternatives=process.env.SWOOSH_SOURCE_ALTERNATIVES==="1";
 // New full-replay default is the user's one-sided housing. 0 is the historical comparison only.
 const mountSide=Number(process.env.SWOOSH_MOUNT_SIDE??1),mountGap=Number(process.env.SWOOSH_MOUNT_GAP??.015),mountDepth=Number(process.env.SWOOSH_MOUNT_DEPTH??.06);
 const nominal=camerasForMount(mountSide,mountGap,mountDepth);
 const manifest=read(path.join(archive,'source-manifest.json')),api=optics(),cs=api.makeSwoosh14(.12,25).map(c=>mountSide?{...c,position:api.V(mountSide*(mountGap+(c.s===mountSide?mountDepth:0)),c.position.y,c.position.z)}:c),ids=geometry(api,cs,nominal);
 const people=[];for await(const f of records(path.join(players,'panasonic-players.jsonl.gz')))people.push({...f,valid:f.players.length===4&&f.players.filter(p=>p.side===-1).length===2});
 const timeline=createEventTimeline(),sourceAudit=createSourceAudit(),netBridge=createNetBridgeAudit({mountSide,mountGap,mountDepth}),history=createMatchHistory(),tracker=createContinuousMHT({neuralWeight:0,embeddingWeight:0,beam:24,retainStereoSeeds:true,sourcePriorWeight,rapidSurfaceTransitions,courtTopology,advancedPhysics,mountSide,mountGap,mountDepth});
 const candidateKeys=new Set(),segmentation=createRallySegmentation();let contactTail=[],segPlayerIndex=0,identityIndex=-1,identitySample=null;const playerIdentity=createPlayerIdentity();
 const ledger=[],events=[],selectedTimes=[],rayTimes=[];const directEvents=[],directSeen=new Set();let directRecent=[];let index=0,frames=0,source=0,rayFrames=0,stereo=0,selected=0,revisions=0,windows=0,ambiguous=0,longest=0,seg=[],runLength=0,previous=-Infinity;
 function flush(){
  if(!seg.length)return;
  // Same tracker session, including frames without rays. Batch is I/O only.
  const r=tracker.push(seg),asOf=r.asOf;sourcePriorUses+=r.diagnostics.sourcePriorUses??0;
  history.trackWindow({id:windows,rows:r.rows,asOf,revisions:r.revisions});
  const byTime=new Map(seg.map(f=>[f.t,f]));
  const rows=[],trajectory=[];
  for(const f of r.rows){
   while(segPlayerIndex+1<people.length&&people[segPlayerIndex+1].t<=f.t)segPlayerIndex++;
   const p=people[segPlayerIndex]?.t<=f.t?people[segPlayerIndex]:null;
   if(p&&identityIndex!==segPlayerIndex){
    // Process each player observation at most once; missing descriptors remain unknown.
    for(let i=identityIndex+1;i<=segPlayerIndex;i++){const obs=people[i],assoc=playerIdentity.step(obs);identitySample=assoc.status==='conditional_association'?{...obs,players:assoc.players}:obs;}
    identityIndex=segPlayerIndex;
   }
   segmentation.push({t:f.t,readyAt:f.readyAt,selected:f.selected,players:p?identitySample:null});
   if(f.status==='ambiguous')ambiguous++;
   if(f.selected){selected++;selectedTimes.push(f.t);runLength++;longest=Math.max(longest,runLength);
    const raw=byTime.get(f.t).candidates.filter(q=>f.selected.observationIds.includes(q.observationId));
    rows.push({t:f.t,readyAt:f.readyAt,rayEvidence:raw,trackId:f.selected.trackId});
   }else{runLength=0;}
   trajectory.push({t:f.t,readyAt:f.readyAt,hypotheses:supportAggregation?aggregate(f.alternatives):f.alternatives.flatMap(q=>(q.impactHistory?.length?q.impactHistory:[q.event]).map(event=>({event,weight:1/Math.max(1,f.alternatives.length)})))});
  }
  revisions+=r.revisions.length;
  // Actual input-ray pairs in this virtual replay are a distinct advisory lane;
  // no selected MHT path, source XYZ, or reference result enters the lane.
  // Carry actual selected ray rows across window edges, grouped by the
  // conditional track ID. Never equate it with certified ball identity.
  const combined=[...contactTail,...rows],grouped=new Map();
  for(const f of combined){if(!grouped.has(f.trackId))grouped.set(f.trackId,[]);grouped.get(f.trackId).push(f);}
  const candidates=collect({trajectory});
  for(const group of grouped.values())candidates.push(...collect({rows:group,racketSigmaMultiplier,racketDiagnostics}));
  contactTail=combined.filter(f=>f.t>=seg.at(-1).t-.25);
  const fresh=candidates.filter(e=>{const key=JSON.stringify([e.kind,e.t,e.side,e.source,e.xyz]);if(candidateKeys.has(key))return false;candidateKeys.add(key);return true;});
  const h=reconstruct(candidates,{beam:12,maxGroups:30,asOf,offline:true});
  timeline.appendWindow({start:seg[0].t,end:seg.at(-1).t,events:fresh.map((e,i)=>({...e,id:'window-'+windows+'-'+i,kind:'contact_candidate',contactKind:e.kind,confirmed:false}))});
  // A conditional hypothesis is NOT an independent contact witness.
  const leading=h.hypotheses?.[0]?.events??[];
  for(const e of leading)events.push({t:e.t,kind:e.kind,side:e.side,confirmed:false});
  const decision=judgeRally({events:leading.map(e=>({...e,confirmed:false})),coverageComplete:false});
  ledger.push({start:seg[0].t,end:seg.at(-1).t,frames:seg.length,selected:r.rows.filter(f=>f.selected).length,history:h.status,conditionalWinner:h.leadingOutcome??null,decision});
  windows++;seg=[];
 }
 for await(const row of records(path.join(archive,'source-and-virtual.jsonl.gz'))){
  if(row.frame!==frames++||row.t<=previous)throw Error('source clock mismatch');previous=row.t;
  sourceAudit.push(row);
  flightGaps?.push(row);
  const t=row.t,z=row.modes?.['rate-aware']?.source,xyz=z?.p?.xyz;
  while(index+1<people.length&&Math.abs(people[index+1].t-t)<=Math.abs(people[index].t-t))index++;
  const raw=xyz?projectFrame(api,cs,xyz,people[index],t).qualified:[];
  const extra=useAlternatives?(row.modes?.['rate-aware']?.sourceAlternatives??[]):[];
  if(!Array.isArray(extra)||extra.length>4)throw Error('invalid source alternatives');
  const readyAt=Math.max(t+.25+(manifest.sourceDelay??0),z?.p?.readyAt??t,...extra.map(p=>p.readyAt??t));
  const prior=z?.p?.sourceNeuralPrior;const usablePrior=prior?.sourceFrame===row.frame&&prior?.sources?.some(q=>q.camera==="panasonic"&&q.frame===z.p.frame)&&prior?.sources?.some(q=>q.camera==="gopro"&&q.frame===z.p.gopro_frame)?prior:null;sourcePriorFrames+=+!!usablePrior;
  const groups=[];
  if(raw.length)groups.push({id:'leading',rays:raw,prior:usablePrior});
  extra.forEach((p,i)=>{
   if(p.source!=='two_source_rays'||p.frame!==row.frame||!Number.isInteger(p.gopro_frame)||!Array.isArray(p.xyz)||p.xyz.length!==3||!p.xyz.every(Number.isFinite)||!Array.isArray(p.a)||!Array.isArray(p.b))throw Error('invalid alternative source provenance');
   const rays=projectFrame(api,cs,p.xyz,people[index],t).qualified;
   if(rays.length)groups.push({id:'alt'+i,rays,prior:null});
  });
  alternativeFrames+=+!!extra.length;alternativeRayFrames+=+groups.some(g=>g.id!=='leading');multipleRayGroups+=+(groups.length>1);
  source+=+!!xyz;rayFrames+=+(groups.length>0);stereo+=+groups.some(g=>g.rays.length===2);
  if(groups.length)rayTimes.push(t);
  const f={t,readyAt,sourceNeuralPrior:usablePrior,candidates:groups.flatMap(g=>g.rays.map(r=>({...r,camera:ids.get(r.camera),observationId:row.frame+'/'+ids.get(r.camera)+(g.id==='leading'?'':'/'+g.id),readyAt,...(useAlternatives?{sourceHypothesisId:g.id,sourceNeuralPrior:g.prior}:{})})))};
  history.observe({...f,frame:row.frame,sourcePresent:!!xyz});
  netBridge.push(f); // independent advisory lane; never sent to scoring
  // Contact candidates from virtual measured pairs, independent of MHT
  // selection and compute-window boundaries. Still simulated, unconfirmed.
  if(f.candidates.length===2&&(!useAlternatives||groups.length===1)){
   directRecent.push({t,readyAt,rayEvidence:f.candidates});while(directRecent.length&&t-directRecent[0].t>.25)directRecent.shift();
   for(const e of collect({rows:directRecent})){
    const k=e.kind+':'+e.t.toFixed(5)+':'+e.side;if(directSeen.has(k))continue;directSeen.add(k);
    directEvents.push({...e,id:'direct-virtual:'+k,kind:'contact_candidate',contactKind:e.kind,confirmed:false,source:'virtual_raw_pair_advisory'});
   }
  }else if(directRecent.length&&t-directRecent.at(-1).t>.12)directRecent=[];
  if(seg.length>=100)flush();
  seg.push(f);
  if(frames%40000===0)console.log('LATEST_SCORE_PROGRESS '+JSON.stringify({frames,source,rayFrames,selected,windows}));
 }
 flush();if(frames!==manifest.frames||tracker.snapshot().framesProcessed!==frames)throw Error('incomplete match');
 const comparison=reference.rows.filter(q=>q.outcome).map(q=>{
  const t=q.outcome.terminalTime,near=x=>Math.abs(x-t)<=.75;
  const decisions=ledger.filter(w=>w.start<=t+.75&&w.end>=t-.75).map(w=>w.decision);
  const awards=decisions.filter(w=>w.status==='terminal');
  return {id:q.id,t,historicalWinnerSide:q.outcome.winnerSide,referenceVerified:false,rayFrames:rayTimes.filter(near).length,selectedFrames:selectedTimes.filter(near).length,contactCandidates:events.filter(e=>near(e.t)&&e.kind!=='cross_net').length,swooshWinnerSide:awards.length===1?awards[0].winnerSide:null,status:awards.length===1?'terminal':'review'};
 });
 const confirmed=ledger.filter(w=>w.decision.status==='terminal');
 // Racket-like acceleration from a 120mm stereo pair is not racket evidence.
 // Retain every raw candidate for the audit, but keep unresolved racket
 // impulses out of the match timeline unless independently observed later.
 const directRacketUnresolved=directEvents.filter(e=>e.contactKind==='racket').length;
 for(const e of directEvents)if(e.contactKind!=='racket')timeline.append(e);
 const segmentationReport=segmentation.report();
 if(segmentationReport.frames!==frames)throw Error('incomplete segmentation');
 for(const e of segmentationReport.events)timeline.append(e);
 const timelineReport=timeline.snapshot(),physicalAudit=sourceAudit.report(),bridgeReport=netBridge.report(),historyReport=history.report({expectedFrames:manifest.frames});
 // The archive lacks independently verified roster/start and adjudicated
 // game-state events. Do not initialize a fictitious 0:0 match or use reference outcomes.
 const jointInput=jointInputFile?read(jointInputFile):null;
 // Advisory segmentation events share the history but cannot act as verified game transitions.
 const persistentState=jointInput?replayPersistentGameState([...jointInput.events,...segmentationReport.events],jointInput.config):replayPersistentGameState(segmentationReport.events,{});
 const groups=jointInput?.physicalGroups??[];
 // Validate candidate observation references against the full frame journal.
 // Membership is not a certificate of identity, contact, or legal play.
 if(jointInput){
  const available=new Map();for(const f of history.records())for(const id of f.observationIds)available.set(id,f);
  for(const g of groups)for(const p of g.paths)for(const id of p.observationIds??[]){const f=available.get(id);if(!f||f.readyAt>p.readyAt)throw Error('physical path references unavailable archived observation: '+id);}
 }
 const joint=joinHypotheses(persistentState,groups);
 // The rules engine is a distinct input-replay lane. It cannot certify
 // raw candidates or external claims. Never load the reference into this lane.
 const verifiedInput=verifiedTimelineFile?read(verifiedTimelineFile):null;
 if(verifiedInput&&(!Array.isArray(verifiedInput.events)||!verifiedInput.config||verifiedInput.config.duration!==manifest.duration))throw Error('invalid verified timeline input or duration');
 if(verifiedInput&&verifiedInput.events.some(e=>!Number.isFinite(e.t)||e.t>manifest.duration))throw Error('verified event outside recording');
 const referee=replayMatchTimeline([...timelineReport.events,...(verifiedInput?.events??[])],verifiedInput?.config??{});
 const refereeReport={status:referee.status,reason:referee.reason,complete:referee.complete,verifiedInputPoints:referee.points.length,confirmedPrefix:referee.confirmedPrefix,score:referee.score,autonomousScoreCertified:false};
 fs.mkdirSync(out,{recursive:true});
 fs.writeFileSync(path.join(out,'verified-input-referee.json'),JSON.stringify(referee,null,2));
 const report={mount:{side:mountSide,gap:mountGap,depth:mountDepth,geometry:nominal,measured:false},supportAggregation,advancedPhysics,courtTopology,rapidSurfaceTransitions,racketSigmaMultiplier,racketDiagnostics,referee:refereeReport,useAlternatives,alternativeFrames,alternativeRayFrames,multipleRayGroups,sourcePriorWeight,sourcePriorUses,sourcePriorFrames,frames,source,rayFrames,stereo,windows,selected,ambiguous,revisions,longestObservedRun:longest,events:events.length,confirmedPoints:confirmed.length,score:null,realScore:null,matchHistory:historyReport.summary,continuousMHT:tracker.snapshot(),playerIdentity:playerIdentity.report(),rallySegmentation:{frames:segmentationReport.frames,counts:segmentationReport.counts,attempts:segmentationReport.attempts.length,scoreEligible:false},uniqueWindowCandidates:candidateKeys.size,persistentGameState:{status:persistentState.status,reason:persistentState.reason,hypotheses:persistentState.hypotheses.length,officialScore:null},jointBallGame:{status:joint.status,reason:joint.reason,pairCount:joint.pairCount,hypotheses:joint.hypotheses.length,officialScore:null},timeline:timelineReport.summary,directVirtualCandidates:directEvents.length,directVirtualRacketUnresolved:directRacketUnresolved,directVirtualTimelineCandidates:directEvents.length-directRacketUnresolved,netBlindZoneBridge:{counts:bridgeReport.counts,hypotheses:bridgeReport.events.length,confirmed:false,scoreEligible:false},physicalAudit:{...physicalAudit,contacts:physicalAudit.contacts.length,racketCandidates:physicalAudit.racketCandidates.length},reference:validateReference(reference),comparison,limitations:['Full original-video source journal; virtual reprojected rays, not actual B0224 images. Source clock is not verified.','Virtual pixel neural/embedding weights remain zero: no virtual pixel scores exist. Optional shared source-pair score is an offline advisory ranking prior, not independent product-camera evidence.','Continuous physical tracking does not establish ball identity or independently segmented points; no stable team mapping, legal serve, complete rally coverage or independently verified event witness. FIP returns review, not a point.','Score is unknown, not 0:0. Historical winner sides are not verified real match score.']};
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,'report.json'),JSON.stringify(report,null,2));fs.writeFileSync(path.join(out,'window-ledger.json'),JSON.stringify(ledger));fs.writeFileSync(path.join(out,'event-timeline.json'),JSON.stringify(timelineReport));fs.writeFileSync(path.join(out,'physical-evidence.json'),JSON.stringify(physicalAudit));fs.writeFileSync(path.join(out,'direct-virtual-evidence.json'),JSON.stringify(directEvents));fs.writeFileSync(path.join(out,'net-blind-zone-bridge.json'),JSON.stringify(bridgeReport,null,2));fs.writeFileSync(path.join(out,'match-history.json'),JSON.stringify(historyReport,null,2));fs.writeFileSync(path.join(out,'persistent-game-state.json'),JSON.stringify(persistentState,null,2));fs.writeFileSync(path.join(out,'joint-ball-game.json'),JSON.stringify(joint,null,2));fs.writeFileSync(path.join(out,'rally-segmentation.json'),JSON.stringify(segmentationReport,null,2));
 await pipeline(Readable.from((function*(){for(const f of history.records())yield JSON.stringify(f)+'\n';})()),zlib.createGzip(),fs.createWriteStream(path.join(out,'match-history-frames.jsonl.gz')));
 if(flightGaps)fs.writeFileSync(path.join(out,'flight-gap-audit.json'),JSON.stringify(flightGaps.report(manifest.frames),null,2)+'\n');
 console.log('LATEST_SCORE_REPLAY '+JSON.stringify(report));
}
module.exports={geometry,replay};
if(require.main===module)replay(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
