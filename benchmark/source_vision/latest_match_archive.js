'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {runSwoosh}=require('../../engine/index');
const {pair}=require('../../research/optics-lab/asymmetric');
const {originalConfig}=require('./virtual_four');
const profile=require('./original-profile.json');
const root=path.resolve(__dirname,'../..'),read=p=>fs.readFileSync(path.join(root,p),'utf8'),json=p=>JSON.parse(read(p));
const A=json('src/blocks/07-sw11Data.json'),B=json('src/blocks/11-sw14Data.json');
const {coverageIndex}=require('../coverage');
const noop=()=>{},nodes=new Map(),leaf=()=>({addEventListener:noop,style:{},classList:{add:noop,remove:noop,toggle:noop},getContext:()=>new Proxy({},{get:()=>noop}),querySelectorAll:()=>[],getBoundingClientRect:()=>({width:800,height:480})});
const document={getElementById(id){if(!nodes.has(id))nodes.set(id,leaf());return nodes.get(id)},querySelectorAll:()=>[],addEventListener:noop,createElement:leaf};
const runtime=read('src/blocks/01-runtime.js'),block=read('src/blocks/08-runtime.js'),layout=read('research/padelvic-pilot/real14/layout.js');
const hook=/setup\(true\);const tests=selfTests\(\);el\("tests"\)\.textContent=.*?;\nwindow.SWOOSH=/s;
if(!hook.test(runtime)||block.indexOf('(()=>{')<0)throw Error('legacy extraction changed');
const api=Function('document','window','requestAnimationFrame','cancelAnimationFrame',runtime.replace(hook,'window.SWOOSH=')+block.slice(0,block.indexOf('(()=>{'))+layout+'\nreturn {judgeSwoosh11,makeSwoosh11,makeSwoosh14,normaliseObservation,stereo11,rallyPhaseBefore9,W,H};')(document,{},()=>1,noop);
assert.equal(api.W,profile.width);assert.equal(api.H,profile.height);
const optics={ray:api.normaliseObservation,judge:api.judgeSwoosh11,stereo:api.stereo11};
const cams=api.makeSwoosh14(profile.baselineMeters,profile.yawDegrees);
for(const c of cams){
 const matches=pair(originalConfig,c.s);
 assert(matches.some(m=>['x','y','z'].every(k=>Math.abs(c.position[k]-m.position[k])<1e-10&&Math.abs(c.forward[k]-m.forward[k])<1e-10)));
}
const reference=json('benchmark/source_vision/reference_inventory.json');
const {validateReference}=require('./reference_gate');
const rows=[];
function audit(id,frames,cameras,old){
 const args={frames,cameras,optics,mode:'rate-aware',rallyActiveAt:t=>api.rallyPhaseBefore9(api.stereo11(frames,cameras),t)};
 // Independent side-by-side replay of exactly the historical packet inputs.
 const plain=runSwoosh(args),mono=runSwoosh({...args,rayContinuity:true,multimodalResearch:{immOptions:{depthMixture:true},monoGlassResearch:true,fixedLagResearch:true}}),coast=runSwoosh({...args,rayContinuity:{monoEnabled:false}});
 for(const k of ['mht','contacts','fip','acceptedWitnesses','replay']){assert.deepEqual(mono[k],plain[k]);assert.deepEqual(coast[k],plain[k]);}
 const d=plain.replay.legacy.decision??null;
 assert.equal(d?.winnerSide??null,old?.decision?.winnerSide??null);
 assert.equal(d?.readyAt??null,old?.decision?.readyAt??null);
 assert(mono.rayFlight.every(x=>!x.confirmed&&!x.identityCertified));
 const summarize=q=>({stereo:q.rayFlight.filter(x=>x.status==='stereo').length,mono:q.rayFlight.filter(x=>x.status==='mono').length,coast:q.rayFlight.filter(x=>x.status==='coast').length,unavailable:q.rayFlight.filter(x=>!x.xyz).length,tracks:new Set(q.rayFlight.filter(x=>x.xyz).map(x=>x.trackId)).size});
 const m=mono.multimodal;
 rows.push({id,research:{positions:m.trajectory.filter(x=>x.xyz).length,hypothesisFrames:m.trajectory.filter(x=>x.hypotheses.length).length,monoContacts:m.monoGlass.events.length,glassContacts:m.contacts.length,revised:m.fixedLag.positions.length,refinedContacts:m.fixedLag.contacts.length},fipDecision:plain.fip,frames:frames.length,rayFrames:plain.replay.tracked.filter(x=>x.rayEvidence.length).length,oneRay:plain.replay.tracked.filter(x=>x.rayEvidence.length===1).length,legacy:d,mht:plain.mht.length,contacts:plain.contacts.length,fip:plain.fip.status,mono:summarize(mono),coast:summarize(coast)});
}
for(const r of A.rows){const m=r.modes['0.12'];if(m.tested)audit(r.id,m.frames,api.makeSwoosh11(.12),m.verdict);}
for(const r of B.rows){const m=r.compare['25'];if(Array.isArray(m.packed))audit(r.id,m.packed,cams,m.filtered);}
const coverage=coverageIndex(A,B),sum=k=>rows.reduce((s,r)=>s+r[k],0),totals={clips:rows.length,frames:sum('frames'),rayFrames:sum('rayFrames'),oneRay:sum('oneRay'),mht:sum('mht'),contacts:sum('contacts'),legacy:rows.filter(r=>r.legacy).length,fipConfirmed:rows.filter(r=>r.fip==='terminal').length};
for(const mode of ['mono','coast'])totals[mode]=Object.fromEntries(['stereo','mono','coast','unavailable','tracks'].map(k=>[k,rows.reduce((s,r)=>s+r[mode][k],0)]));
const comparison=reference.rows.filter(r=>r.outcome).map(r=>{const q=rows.find(x=>x.id===r.id);return {id:r.id,t:r.outcome.terminalTime,referenceWinnerSide:r.outcome.winnerSide,covered:!!q,legacyWinnerSide:q?.legacy?.winnerSide??null,legacyReadyAt:q?.legacy?.readyAt??null,fipWinnerSide:q?.fipDecision?.winnerSide??null,fipStatus:q?.fipDecision?.status??'not_replayed'};});
 const research=Object.fromEntries(['positions','hypothesisFrames','monoContacts','glassContacts','revised','refinedContacts'].map(k=>[k,rows.reduce((s,r)=>s+r.research[k],0)]));
const report={profile,totals,research,comparison,reference:validateReference(reference),rows,coverage:{duration:coverage.duration,coveredSeconds:coverage.coveredSeconds,uncoveredSeconds:coverage.uncoveredSeconds},fullMatchPass:false,limitations:['Historical virtual packets, unchanged, not actual B0224 recordings.','No independent 3D truth for archive packets. Counts are coverage only.','No new point decisions or certified contacts.']};
fs.writeFileSync(process.argv[2],JSON.stringify(report,null,2));console.log('LATEST_ARCHIVE_SCORE '+JSON.stringify({totals,research,comparison,reference:report.reference,coverage:report.coverage}));
