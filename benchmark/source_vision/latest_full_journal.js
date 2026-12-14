'use strict';
// Reuse the full original-video journal. No manual outcome labels enter tracking.
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),readline=require('node:readline');
const {createIMMFlightTracker}=require('../../engine/vision/imm-flight');
const {smoothFixedLag}=require('../../engine/vision/fixed-lag');
const {validateReference}=require('./reference_gate');
const reference=require('./reference_inventory.json');
const root=path.resolve(__dirname,'../..'),read=p=>fs.readFileSync(path.join(root,p),'utf8');
function optics(){
 const noop=()=>{},nodes=new Map(),leaf=()=>({addEventListener:noop,style:{},classList:{add:noop,remove:noop,toggle:noop},getContext:()=>new Proxy({},{get:()=>noop}),querySelectorAll:()=>[],getBoundingClientRect:()=>({width:800,height:480})});
 const document={getElementById(id){if(!nodes.has(id))nodes.set(id,leaf());return nodes.get(id)},querySelectorAll:()=>[],addEventListener:noop,createElement:leaf};
 const runtime=read('src/blocks/01-runtime.js'),block=read('src/blocks/08-runtime.js'),layout=read('research/padelvic-pilot/real14/layout.js');
 const hook=/setup\(true\);const tests=selfTests\(\);el\("tests"\)\.textContent=.*?;\nwindow.SWOOSH=/s;
 if(!hook.test(runtime)||block.indexOf('(()=>{')<0)throw Error('legacy extraction changed');
 return Function('document','window','requestAnimationFrame','cancelAnimationFrame',runtime.replace(hook,'window.SWOOSH=')+block.slice(0,block.indexOf('(()=>{'))+layout+'\nreturn {makeSwoosh14,normaliseObservation,W,H};')(document,{},()=>1,noop);
}
async function run(journal,manifest,original){
 const api=optics(),cameras=new Map(api.makeSwoosh14(.12,25).map(c=>[c.id,c]));
 const tr=createIMMFlightTracker({temporal:true,depthMixture:true}),base=createIMMFlightTracker({temporal:true});
 const counts={frames:0,sourceSelected:0,rayFrames:0,monoFrames:0,stereoFrames:0,basePositions:0,baseRetained:0,positions:0,hypothesisFrames:0,ambiguousFrames:0,revised:0,refinedContacts:0};
 const recent=[],revisions=new Map(),contacts=new Map(),windows=new Set(),comparison=reference.rows.filter(r=>r.outcome).map(r=>({id:r.id,t:r.outcome.terminalTime,referenceWinnerSide:r.outcome.winnerSide,sourceFrames:0,virtualRayFrames:0,spatialHypothesisFrames:0,refinedContacts:[],fipWinnerSide:null,fipStatus:'review_missing_verified_coverage'}));
 let previous=-Infinity;
 for await(const line of readline.createInterface({input:fs.createReadStream(journal).pipe(zlib.createGunzip()),crlfDelay:Infinity})){
  if(!line)continue;const r=JSON.parse(line),m=r.modes?.['rate-aware'];
  if(r.frame!==counts.frames||!Number.isFinite(r.t)||r.t<=previous||!m)throw Error('incomplete source journal');previous=r.t;counts.frames++;
  const raw=(m.observations??[]).filter(o=>cameras.has(o.id)&&o.u>=0&&o.u<api.W&&o.v>=0&&o.v<api.H);
  const rayEvidence=raw.map(o=>{const c=cameras.get(o.id),d=api.normaliseObservation(c,o);return {camera:c.id,side:c.s,origin:[c.position.x,c.position.y,c.position.z],direction:[d.x,d.y,d.z],angularSigma:.0005,provenance:'input_ray'};});
  // Source replay releases rows after a 250ms queue; readiness also depends on source reconstruction.
  const f={t:r.t,readyAt:Math.max(r.t+.25+(manifest.sourceDelay??0),m.source?.p?.readyAt??r.t),rayEvidence};
  const b=base.step(f),q=tr.step(f);counts.sourceSelected+=+!!m.source;counts.rayFrames+=+(rayEvidence.length>0);counts.monoFrames+=+(rayEvidence.length===1);counts.stereoFrames+=+(rayEvidence.length===2);counts.basePositions+=+!!b.xyz;counts.baseRetained+=+(b.hypotheses.length>0);counts.positions+=+!!q.xyz;counts.hypothesisFrames+=+(q.hypotheses.length>0);counts.ambiguousFrames+=+(q.status==='ambiguous');
  for(const p of comparison)if(Math.abs(r.t-p.t)<=.75){p.sourceFrames+=+!!m.source;p.virtualRayFrames+=+(rayEvidence.length>0);p.spatialHypothesisFrames+=+(q.hypotheses.length>0);}
  recent.push(f);while(recent.length&&f.t-recent[0].t>.5+1e-8)recent.shift();
  if(rayEvidence.length===2&&recent.length>=10&&recent.slice(-3).every(x=>x.rayEvidence.length===2)&&recent.at(-4)?.rayEvidence.length!==2&&recent.some(x=>x.rayEvidence.length===1)){
   const s=smoothFixedLag(recent);
   for(const w of s.windows)windows.add(w.from+'/'+w.to);
   for(const p of s.positions)revisions.set(p.t,p);
   for(const e of s.contacts){if(e.confirmed||e.scoreEligible)throw Error('unsafe refinement');contacts.set(e.kind+'/'+e.t,e);}
  }
  if(counts.frames%10000===0)console.log('LATEST_FULL_PROGRESS '+JSON.stringify({frames:counts.frames,t:r.t,positions:counts.positions}));
 }
 counts.revised=revisions.size;counts.refinedContacts=contacts.size;
 for(const p of comparison)p.refinedContacts=[...contacts.values()].filter(e=>Math.abs(e.t-p.t)<=.75);
 const sourceComplete=counts.frames===manifest.frames&&original.sourceComplete===true&&Math.abs(manifest.duration-reference.durationSeconds)<=1;
 return {counts,sourceDuration:manifest.duration,sourceComplete,windows:windows.size,reference:validateReference(reference),comparison,confirmedPoints:0,score:null,fullMatchPass:false,limitations:['Full source journal from original Panasonic and GoPro when available; virtual projections only, not physical B0224 video.','No raw virtual sensor frames or synchronized impulse evidence in journal.','No independently verified rally coverage and stable team reference; no valid score comparison or automatic awards.','Fixed-lag uses conservative source release latency.']};
}
if(require.main===module){const [source,original,out]=process.argv.slice(2),manifest=JSON.parse(fs.readFileSync(path.join(source,'source-manifest.json'))),report=JSON.parse(fs.readFileSync(path.join(original,'full-replay-report.json')));run(path.join(original,'source-and-virtual.jsonl.gz'),manifest,report).then(q=>{fs.mkdirSync(path.dirname(out),{recursive:true});fs.writeFileSync(out,JSON.stringify(q,null,2));console.log('LATEST_FULL '+JSON.stringify(q));}).catch(e=>{console.error(e);process.exitCode=1;});}
module.exports={run};
