'use strict';
const fs=require('node:fs'),path=require('node:path'),{performance}=require('node:perf_hooks'),assert=require('node:assert/strict');
const {runSwoosh,unifiedStateAt}=require('../engine/index');
const root=path.resolve(__dirname,'..'),read=p=>fs.readFileSync(path.join(root,p),'utf8'),json=p=>JSON.parse(read(p));
const A=json('src/blocks/07-sw11Data.json'),B=json('src/blocks/11-sw14Data.json');
 const noop=()=>{},nodes=new Map(),leaf=()=>({addEventListener:noop,style:{},classList:{add:noop,remove:noop,toggle:noop},getContext:()=>new Proxy({},{get:()=>noop}),querySelectorAll:()=>[],getBoundingClientRect:()=>({width:800,height:480})});
 const document={getElementById(id){if(!nodes.has(id))nodes.set(id,leaf());return nodes.get(id)},querySelectorAll:()=>[],addEventListener:noop,createElement:leaf};
 const runtime=read("src/blocks/01-runtime.js"),block=read("src/blocks/08-runtime.js"),layout=read("research/padelvic-pilot/real14/layout.js");
 const hook=/setup\(true\);const tests=selfTests\(\);el\("tests"\)\.textContent=.*?;\nwindow.SWOOSH=/s;
 if(!hook.test(runtime)||block.indexOf("(()=>{")<0)throw Error("Legacy extraction changed; update adapter explicitly");
 const source=runtime.replace(hook,"window.SWOOSH=")+block.slice(0,block.indexOf("(()=>{"))+layout;
 const api=Function("document","window","requestAnimationFrame","cancelAnimationFrame",source+"\nreturn {judgeSwoosh11,makeSwoosh11,makeSwoosh14,normaliseObservation,stereo11,rallyPhaseBefore9};")(document,{},()=>1,noop);

const rows=[];
function check(id,layout,frames,cameras,baseline){
 const optics={ray:api.normaliseObservation,judge:api.judgeSwoosh11,stereo:api.stereo11};
 const stereo=api.stereo11(frames,cameras);
 const row={id,layout,frames:frames.length,modes:{}};
 for(const mode of ['v2','adaptive','rate-aware']){
  const start=performance.now(),q=runSwoosh({frames,cameras,optics,mode,rallyActiveAt:t=>api.rallyPhaseBefore9(stereo,t)}),ms=performance.now()-start;
  const d=q.replay.legacy.decision??null,old=baseline?.decision??null;
  assert.equal(d?.winnerSide??null,old?.winnerSide??null,'legacy winner changed');
  assert.equal(d?.readyAt??null,old?.readyAt??null,'legacy timing changed');
  assert.equal(q.fip.status,'review','archive must abstain without verified coverage');
  assert.equal(q.replay.events.length,0,'no archive match score');
  assert.ok(q.mht.every(p=>p.confirmed===false&&p.readyAt>=p.t));
  assert.ok(q.contacts.every(p=>p.confirmed===false));
  if(q.mht.length)assert.equal(unifiedStateAt(q,q.mht[0].readyAt-1e-6).count,0);
  row.modes[mode]={observed3D:q.replay.tracked.filter(r=>r.observed).length,mono:q.replay.tracked.filter(r=>r.evidenceMode==='mono').length,fused:q.replay.fused.length,mht:q.mht.length,contacts:q.contacts.length,netCandidates:q.replay.netCandidates.length+q.replay.netReversalCandidates.length,legacy:d?{winnerSide:d.winnerSide,t:d.t??d.readyAt,readyAt:d.readyAt}:null,fip:q.fip.status,fipReason:q.fip.reason??null,checks:q.stats.checks,peak:q.stats.peak,ms};
 }
 rows.push(row);
}
for(const r of A.rows){const m=r.modes['0.12'];if(m.tested)check(r.id,11,m.frames,api.makeSwoosh11(.12),m.verdict)}
for(const r of B.rows){const m=r.compare['25'];if(Array.isArray(m.packed))check(r.id,14,m.packed,api.makeSwoosh14(.12,25),m.filtered)}
const totals={clips:rows.length,frames:rows.reduce((s,r)=>s+r.frames,0),modes:{}};
for(const mode of ['v2','adaptive','rate-aware']){const a=rows.map(r=>r.modes[mode]);totals.modes[mode]={...Object.fromEntries(['observed3D','mono','fused','mht','contacts','netCandidates','checks','ms'].map(k=>[k,a.reduce((s,r)=>s+r[k],0)])),peak:Math.max(...a.map(r=>r.peak)),legacyDecisions:a.filter(r=>r.legacy).length,fipConfirmed:a.filter(r=>r.fip==='terminal').length};}
const out={totals,rows,limitations:['Only embedded archive packets, not original video.','MHT contacts and legacy decisions are not independently validated.','No trusted coverage, racket or player identity input.','Timings are single batch runs including legacy optics, not embedded device latency.']};
if(process.argv[2])fs.writeFileSync(process.argv[2],JSON.stringify(out,null,2)+'\n');
console.log('UNIFIED_PANASONIC '+JSON.stringify(totals));
