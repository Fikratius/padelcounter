'use strict';
// Reproject the exact archived selected positions. No labels enter projection.
// Unknown player coverage remains unknown; scenarios are not real detections.
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),readline=require('node:readline');
const {createIMMFlightTracker}=require('../../engine/vision/imm-flight');
const {smoothFixedLag}=require('../../engine/vision/fixed-lag');
const {contactCandidates}=require('../../engine/vision/contact-candidates');
const {reconstruct}=require('../../engine/vision/event-history');
const {optimize}=require('../../engine/vision/rally-global');
const profile=require('./original-profile.json');
const root=path.resolve(__dirname,'../..'),read=p=>fs.readFileSync(path.join(root,p),'utf8');
async function* records(p){for await(const line of readline.createInterface({input:fs.createReadStream(p).pipe(zlib.createGunzip()),crlfDelay:Infinity}))if(line)yield JSON.parse(line);}
function optics(){
 const noop=()=>{},nodes=new Map(),leaf=()=>({addEventListener:noop,style:{},classList:{add:noop,remove:noop,toggle:noop},getContext:()=>new Proxy({},{get:()=>noop}),querySelectorAll:()=>[],getBoundingClientRect:()=>({width:800,height:480})});
 const document={getElementById(id){if(!nodes.has(id))nodes.set(id,leaf());return nodes.get(id)},querySelectorAll:()=>[],addEventListener:noop,createElement:leaf};
 const runtime=read('src/blocks/01-runtime.js'),block=read('src/blocks/08-runtime.js'),layout=read('research/padelvic-pilot/real14/layout.js');
 const hook=/setup\(true\);const tests=selfTests\(\);el\("tests"\)\.textContent=.*?;\nwindow.SWOOSH=/s;
 if(!hook.test(runtime)||block.indexOf('(()=>{')<0)throw Error('legacy extraction changed');
 const src=runtime.replace(hook,'window.SWOOSH=')+block.slice(0,block.indexOf('(()=>{'))+layout;
 return Function('document','window','requestAnimationFrame','cancelAnimationFrame',src+'\nreturn {makeSwoosh14,normaliseObservation,observe,V,W,H};')(document,{},()=>1,noop);
}

function projectFrame(api,cameras,xyz,obs,t){
 const fresh=!!obs&&Math.abs(obs.t-t)<=.10+1e-8;
 const people=fresh?obs.players.filter(p=>Array.isArray(p.xy)&&p.xy.length===2&&p.xy.every(Number.isFinite)).map(p=>({x:p.xy[1]-10,y:p.xy[0]-5,r:.25,h:1.75})):[],complete=fresh&&obs.valid===true&&people.length===4;
 const q=api.V(xyz[1]-10,xyz[0]-5,xyz[2]),out={legacy:[],ideal:[],partial:[],qualified:[],complete,knownPlayers:people.length,reason:{},sub4:0};
 for(const c of cameras.filter(c=>c.s===Math.sign(q.x))){
  const a=api.observe(c,q,[]),b=api.observe(c,q,people);
  const toRay=k=>{const o={id:c.id,u:Math.round(k.q.u*api.W*8)/8,v:Math.round(k.q.v*api.H*8)/8};if(o.u<0||o.u>=api.W||o.v<0||o.v>=api.H)return null;const d=api.normaliseObservation(c,o);return {camera:c.id,side:c.s,origin:[c.position.x,c.position.y,c.position.z],direction:[d.x,d.y,d.z],angularSigma:.0005,provenance:'input_ray'};};
  const reason=!a.ok?(a.q?'mesh_or_fov':'fov'):!b.ok?'known_player':b.px<4?'sub4':b.fraction<.6?'partial_ball':'qualified';
  out.reason[reason]=(out.reason[reason]??0)+1;
  if(a.ok){const r=toRay(a);if(r)out.ideal.push(r);}
  if(b.ok){const r=toRay(b);if(r){out.partial.push(r);if(complete)out.legacy.push(r);if(b.px>=4&&b.fraction>=.6)out.qualified.push(r);else out.sub4+=+(b.px<4);}}
 }
 return out;
}
function counter(){return {any:0,mono:0,stereo:0,run:0,longestRun:0,runs:0,framesInRuns5:0};}
function update(c,n){c.any+=+(n>0);c.mono+=+(n===1);c.stereo+=+(n===2);if(n){if(!c.run)c.runs++;c.run++;c.longestRun=Math.max(c.longestRun,c.run);}else{if(c.run>=5)c.framesInRuns5+=c.run;c.run=0;}}
function finish(c){update(c,0);delete c.run;return c;}
function initTrack(options){return {tr:createIMMFlightTracker(options),positions:0,hypotheses:0,observed:0,predicted:0,events:0,recent:[],unique:new Set()};}
function stepTrack(s,f){const q=s.tr.step(f);s.positions+=+!!q.xyz;s.hypotheses+=+(q.hypotheses.length>0);s.observed+=+!!q.observed;s.predicted+=+!!q.predicted;if(q.eventHypothesis){const e=q.eventHypothesis,k=e.kind+'/'+Math.round(e.t*10);if(!s.unique.has(k)){s.unique.add(k);s.events++;}}return q;}
async function run(journal,peopleFile,manifest,outDir){
 const api=optics(),cams=api.makeSwoosh14(.12,25),cameras=cams.map(c=>({id:c.id,s:c.s,position:[c.position.x,c.position.y,c.position.z],forward:[c.forward.x,c.forward.y,c.forward.z],right:[c.right.x,c.right.y,c.right.z]}));
 if(api.W!==1280||api.H!==800||cameras.length!==4)throw Error('wrong geometry');
 const people=[];for await(const f of records(peopleFile))people.push({...f,valid:f.players.length===4&&f.players.filter(p=>p.side===-1).length===2});
 const cfg={base:{},temporal:{temporal:true},depth:{temporal:true,depthMixture:true},aware:{temporal:true,depthMixture:true,observability:true}};
 const variants=['legacy','ideal','partial','qualified'];
 const modes=Object.fromEntries(variants.map(k=>[k,{...counter(),track:Object.fromEntries(Object.entries(cfg).map(([n,o])=>[n,initTrack(o)])),fixedLagWindows:0,fixedLagPositions:0,fixedLagContacts:[],recent:[],directContacts:[],cluster:[],clusterResults:{attempted:0,fit:0,ambiguous:0,insufficient:0,overflow:0},clusterEvents:[]}]));
 let index=0,frames=0,selected=0,complete=0,unknown=0,knownPartial=0,legacyAny=0,legacyMismatch=0,srcRun=counter(),lastSource=null,sourceJumps=0;
 const reason={},sourceGapHist={},referenceRows=require('./reference_inventory.json').rows.filter(r=>r.outcome).map(r=>({id:r.id,t:r.outcome.terminalTime,referenceWinnerSide:r.outcome.winnerSide,sourceFrames:0,...Object.fromEntries(variants.map(k=>[k,{rays:0,stereo:0,hypotheses:0,contactCandidates:0}]))}));
 const binGap=dt=>dt<=.021?'one_frame':dt<=.061?'2_to_3_frames':dt<=.121?'4_to_6_frames':dt<=.501?'7_to_25_frames':'over_500ms';
 const zip=zlib.createGzip({level:3}),file=fs.createWriteStream(path.join(outDir,'optical-recovery.jsonl.gz'));zip.pipe(file);
 function finalizeCluster(m){
  if(!m.cluster.length)return;const cluster=m.cluster;m.cluster=[];
  if(cluster.length<8)return;
  m.clusterResults.attempted++;
  // A bounded measured cluster is not a certified rally. The full optimizer
  // is exercised here without score labels or oracle event context.
  const rows=cluster.map(x=>x.f),trajectory=cluster.map(x=>x.q);
  const history=reconstruct({rows,trajectory,fixedLag:{contacts:m.fixedLagContacts.filter(e=>e.t>=rows[0].t&&e.t<=rows.at(-1).t)}},{beam:12,maxGroups:30,asOf:Math.max(...rows.map(f=>f.readyAt))});
  const g=optimize({history,rows,cameras,calibration:profile},{maxDuration:2,maxHistories:12,maxSamples:240,asOf:Math.max(...rows.map(f=>f.readyAt))});
  if(g.status==='conditional_fit')m.clusterResults.fit++;else if(g.status==='ambiguous')m.clusterResults.ambiguous++;else if(g.status==='budget_exceeded')m.clusterResults.overflow++;else m.clusterResults.insufficient++;
  for(const e of g.hypotheses?.[0]?.events??[])if(e.kind!=='cross_net')m.clusterEvents.push({kind:e.kind,t:e.t,confirmed:false});
 }
 for await(const row of records(journal)){
  if(row.frame!==frames++)throw Error('journal frame gap');
  const z=row.modes?.['rate-aware']?.source,xyz=z?.p?.xyz,t=row.t,old=row.modes?.['rate-aware']?.observations??[];
  while(index+1<people.length&&Math.abs(people[index+1].t-t)<=Math.abs(people[index].t-t))index++;
  let p=null;if(xyz){selected++;p=projectFrame(api,cams,xyz,people[index],t);complete+=+p.complete;unknown+=+(p.knownPlayers===0);knownPartial+=+(!p.complete&&p.knownPlayers>0);for(const [k,n] of Object.entries(p.reason))reason[k]=(reason[k]??0)+n;
   if(lastSource){const dt=t-lastSource.t,k=binGap(dt);sourceGapHist[k]=(sourceGapHist[k]??0)+1;if(Math.hypot(...xyz.map((v,i)=>v-lastSource.xyz[i]))>45*dt+.15)sourceJumps++;}
   lastSource={t,xyz};
  }
  update(srcRun,+!!xyz);legacyAny+=+(old.length>0);
  if(JSON.stringify(old.map(o=>o.id).sort())!==JSON.stringify((p?.legacy??[]).map(r=>r.camera).sort()))legacyMismatch++;
  const readyAt=Math.max(t+.25+(manifest.sourceDelay??0),z?.p?.readyAt??t);
  const activeRefs=referenceRows.filter(q=>Math.abs(t-q.t)<=.75);for(const a of activeRefs)a.sourceFrames+=+!!xyz;
  const journalRow={frame:row.frame,t,sourceAvailable:!!xyz,playerCoverage:p?.complete?'four_proposals':p?.knownPlayers?'partial_proposals':'unknown',modes:{}};
  for(const k of variants){
   const m=modes[k],rays=(p?.[k]??[]).map(r=>({...r,readyAt}));
   update(m,rays.length);
   const f={t,readyAt,rayEvidence:rays};let q;for(const [name,tr] of Object.entries(m.track)){const a=stepTrack(tr,f);if(name==='aware')q={...a,readyAt};}
   for(const a of activeRefs){const b=a[k];b.rays+=+(rays.length>0);b.stereo+=+(rays.length===2);b.hypotheses+=+(q.hypotheses.length>0);}
   m.recent.push(f);while(m.recent.length&&t-m.recent[0].t>.5+1e-8)m.recent.shift();
   if(rays.length===2&&m.recent.length>=10&&m.recent.slice(-3).every(x=>x.rayEvidence.length===2)&&m.recent.at(-4)?.rayEvidence.length!==2&&m.recent.some(x=>x.rayEvidence.length<2)){
    const s=smoothFixedLag(m.recent);m.fixedLagWindows+=s.windows.length;m.fixedLagPositions+=s.positions.length;
    for(const e of s.contacts)if(!m.fixedLagContacts.some(x=>x.kind===e.kind&&Math.abs(x.t-e.t)<.06))m.fixedLagContacts.push(e);
   }
   if(q.xyz&&q.observed){m.directContacts.push(q);if(m.directContacts.length>3)m.directContacts.shift();for(const e of contactCandidates(m.directContacts))if(!m.clusterEvents.some(x=>x.kind===e.kind&&Math.abs(x.t-e.t)<.06))m.clusterEvents.push(e);}
   // Non-overlapping windows, only for qualified and ideal geometric scenarios.
   if(k==='qualified'||k==='ideal'){
    if(m.cluster.length&&(t-m.cluster[0].f.t>1.8||t-m.cluster.at(-1).f.t>.12))finalizeCluster(m);
    if(rays.length)m.cluster.push({f,q});
   }
   journalRow.modes[k]={rays:rays.length,position:!!q.xyz,hypotheses:q.hypotheses.length};
  }
  if(!zip.write(JSON.stringify(journalRow)+'\n'))await new Promise(r=>zip.once('drain',r));
  if(frames%20000===0)console.log('OPTICAL_PROGRESS '+JSON.stringify({frames,selected,complete,ideal:modes.ideal.any,qualified:modes.qualified.any}));
 }
 for(const m of Object.values(modes))finalizeCluster(m);
 zip.end();await new Promise((resolve,reject)=>{file.on('finish',resolve);file.on('error',reject);});
 if(frames!==manifest.frames)throw Error('incomplete replay');
 for(const a of referenceRows)for(const k of variants)a[k].contactCandidates=modes[k].clusterEvents.filter(e=>Math.abs(e.t-a.t)<=.75).length+modes[k].fixedLagContacts.filter(e=>Math.abs(e.t-a.t)<=.75).length;
 const summary={frames,selected,complete,unknown,knownPartial,legacyAny,legacyMismatch,sourceContinuity:finish(srcRun),sourceGapHist,sourceJumps,reason,referenceRows,variants:Object.fromEntries(Object.entries(modes).map(([k,m])=>[k,{coverage:finish({any:m.any,mono:m.mono,stereo:m.stereo,run:m.run,longestRun:m.longestRun,runs:m.runs,framesInRuns5:m.framesInRuns5}),tracking:Object.fromEntries(Object.entries(m.track).map(([n,s])=>[n,{positions:s.positions,hypotheses:s.hypotheses,observed:s.observed,predicted:s.predicted,events:s.events}])),fixedLagWindows:m.fixedLagWindows,fixedLagPositions:m.fixedLagPositions,fixedLagContacts:m.fixedLagContacts.length,clusterResults:m.clusterResults,eventCandidates:m.clusterEvents.length}])) ,confirmedPoints:0,score:null,limitations:['Reuses original rate-aware selected 3D hypotheses; not certified ball truth. No synthesized gap observations.','Ideal and partial modes are counterfactual geometry bounds, not real camera detections. Partial HOG proposals are unvalidated and unknown players may occlude.','Qualified is an experimental 4px and 3/5-ray threshold, not calibrated recall.','50Hz source timeline, no B0224 sensor imagery; active and retrospective pixel modules cannot run on ray-only archive.','Global optimization on bounded measured clusters, not whole rallies; historical comparison windows are evaluation only, no verified score.']};
 fs.writeFileSync(path.join(outDir,'report.json'),JSON.stringify(summary,null,2));console.log('OPTICAL_RECOVERY '+JSON.stringify(summary));return summary;
}
module.exports={projectFrame,counter,update,finish,optics};
if(require.main===module){const [archive,people,out]=process.argv.slice(2);fs.mkdirSync(out,{recursive:true});run(path.join(archive,'source-and-virtual.jsonl.gz'),path.join(people,'panasonic-players.jsonl.gz'),JSON.parse(fs.readFileSync(path.join(archive,'source-manifest.json'))),out).catch(e=>{console.error(e);process.exitCode=1;});}
