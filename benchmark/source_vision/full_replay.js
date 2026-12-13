'use strict';
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),readline=require('node:readline');
const {createMHT,createRateAwareMHT}=require('../../engine/vision/mht-v2');
const {createMHT:adaptive}=require('../../engine/vision/mht-adaptive');
const {createTeamAssociation}=require('./team'),{surfaceEvidence}=require('./events');
const {packetCandidates,contactCandidates}=require('../../engine/index');
const root=path.resolve(__dirname,'../..'),read=p=>fs.readFileSync(path.join(root,p),'utf8');
const [sourceDir,peopleDir,outDir]=process.argv.slice(2);
const manifest=JSON.parse(fs.readFileSync(path.join(sourceDir,'source-manifest.json')));
const factories={v2:createMHT,adaptive,'rate-aware':createRateAwareMHT};
async function* records(p){
 const stream=fs.createReadStream(p).pipe(zlib.createGunzip());
 for await(const line of readline.createInterface({input:stream,crlfDelay:Infinity}))if(line)yield JSON.parse(line);
}
function optics(){
 const noop=()=>{},nodes=new Map(),leaf=()=>({addEventListener:noop,style:{},classList:{add:noop,remove:noop,toggle:noop},getContext:()=>new Proxy({},{get:()=>noop}),querySelectorAll:()=>[],getBoundingClientRect:()=>({width:800,height:480})});
 const document={getElementById(id){if(!nodes.has(id))nodes.set(id,leaf());return nodes.get(id)},querySelectorAll:()=>[],addEventListener:noop,createElement:leaf};
 const runtime=read('src/blocks/01-runtime.js'),block=read('src/blocks/08-runtime.js'),layout=read('research/padelvic-pilot/real14/layout.js');
 const hook=/setup\(true\);const tests=selfTests\(\);el\("tests"\)\.textContent=.*?;\nwindow.SWOOSH=/s;
 if(!hook.test(runtime)||block.indexOf('(()=>{')<0)throw Error('legacy extraction changed');
 const src=runtime.replace(hook,'window.SWOOSH=')+block.slice(0,block.indexOf('(()=>{'))+layout;
 return Function('document','window','requestAnimationFrame','cancelAnimationFrame',src+'\nreturn {makeSwoosh14,normaliseObservation,observe,V,W,H};')(document,{},()=>1,noop);
}
async function main(){
 fs.mkdirSync(outDir,{recursive:true});
 const people=[];let roster=null,mappings=0,swaps=0,stable=null,pendingTeam=null,repeats=0;
 for await(const f of records(path.join(peopleDir,'panasonic-players.jsonl.gz'))){
  const valid=f.players.length===4&&f.players.filter(p=>p.side===-1).length===2;
  let m={status:'review',nearTeam:null};
  if(valid){if(!roster){try{roster=createTeamAssociation(f.players);}catch{}}if(roster)m=roster.associate(f.players);}
  if(m.nearTeam!=null){mappings++;if(pendingTeam===m.nearTeam)repeats++;else{pendingTeam=m.nearTeam;repeats=1;}if(repeats>=3&&stable!==pendingTeam){if(stable!=null)swaps++;stable=pendingTeam;}}
  else {pendingTeam=null;repeats=0;}
  people.push({...f,valid,mapping:m});
 }
 fs.writeFileSync(path.join(outDir,'team-observations.json'),JSON.stringify({samples:people.length,mapped:mappings,apparentSideChanges:swaps,certified:false,rows:people}));
 const api=optics(),cameras=api.makeSwoosh14(.12,25);
 const modes=Object.fromEntries(Object.entries(factories).map(([m,factory])=>[m,{source:factory(),virtual:factory(),selected:new Map(),sourceRecent:[],virtualRecent:[],report:{sourcePublished:0,surfaceEvidence:[],virtualPublished:0,virtualContacts:[],withPlayers:0,anyCamera:0,bothCameras:0,late:0}}]));
 const queue=[],recent=new Map();let frames=0,flushed=-1,personIndex=0;
 const journal=fs.createWriteStream(path.join(outDir,'source-and-virtual.jsonl.gz'));
 const zip=zlib.createGzip({level:3});zip.pipe(journal);
 const addDistinct=(list,e)=>{if(!list.some(x=>x.kind===e.kind&&Math.abs(x.t-e.t)<.1))list.push(e);};
 async function write(row){if(!zip.write(JSON.stringify(row)+'\n'))await new Promise(r=>zip.once('drain',r));}
 async function flush(f){
  while(personIndex+1<people.length&&Math.abs(people[personIndex+1].t-f.t)<=Math.abs(people[personIndex].t-f.t))personIndex++;
  const obs=people[personIndex],valid=obs?.valid&&Math.abs(obs.t-f.t)<=.10;
  const row={frame:f.frame,t:f.t,modes:{}};
  for(const [name,m] of Object.entries(modes)){
   const z=m.selected.get(f.frame)??null;m.selected.delete(f.frame);
   const p=z?.p,ob=[],rays=[];
   if(p&&valid){
    m.report.withPlayers++;
    const pp=obs.players.map(p=>({x:p.xy[1]-10,y:p.xy[0]-5,r:.25,h:1.75})),q=api.V(p.xyz[1]-10,p.xyz[0]-5,p.xyz[2]);
    for(const c of cameras.filter(c=>c.s===Math.sign(q.x))){
     const k=api.observe(c,q,pp);if(!k.ok)continue;
     const o={id:c.id,u:Math.round(k.q.u*api.W*8)/8,v:Math.round(k.q.v*api.H*8)/8};ob.push(o);
     const d=api.normaliseObservation(c,o);rays.push({camera:c.id,side:c.s,origin:[c.position.x,c.position.y,c.position.z],direction:[d.x,d.y,d.z],angularSigma:.0005});
    }
    if(ob.length)m.report.anyCamera++;if(ob.length===2)m.report.bothCameras++;
   }
   const cand=packetCandidates([{t:f.t,rayEvidence:rays}])[0];cand.frame=f.frame;
   const v=m.virtual.step(cand);
   if(v){m.report.virtualPublished++;m.virtualRecent.push(v);m.virtualRecent=m.virtualRecent.slice(-3);for(const e of contactCandidates(m.virtualRecent))addDistinct(m.report.virtualContacts,e);}
   row.modes[name]={source:z,observations:ob,virtual:v??null};
  }
  flushed=f.frame;await write(row);
 }
 for await(const f of records(path.join(sourceDir,'source.jsonl.gz'))){
  if(f.frame!==frames)throw Error('missing source frame');frames++;
  recent.set(f.frame,f);if(recent.size>512)recent.delete(recent.keys().next().value);
  queue.push({frame:f.frame,t:f.t});
  for(const m of Object.values(modes)){
   const p=m.source.step(f);if(!p)continue;
   p.readyAt+=manifest.sourceDelay;
   const source=recent.get(p.frame)?.candidates.find(c=>c.xyz.every((x,j)=>x===p.xyz[j]));
   if(!source)continue;
   const z={p,source};m.report.sourcePublished++;m.sourceRecent.push(z);m.sourceRecent=m.sourceRecent.slice(-3);
   for(const e of surfaceEvidence(m.sourceRecent))addDistinct(m.report.surfaceEvidence,e);
   if(p.frame<=flushed)m.report.late++;else m.selected.set(p.frame,z);
  }
  while(queue.length&&f.t-queue[0].t>.25)await flush(queue.shift());
  if(frames%10000===0)console.log('REPLAY_PROGRESS '+JSON.stringify({frames,t:f.t}));
 }
 while(queue.length)await flush(queue.shift());
 zip.end();await new Promise((resolve,reject)=>{journal.once('finish',resolve);journal.once('error',reject);});
 const report={frames,sourceDuration:manifest.duration,sourceComplete:frames===manifest.frames&&!manifest.panasonic.limited&&Math.abs(manifest.duration-4388.04)<=1&&!manifest.gopro.limited,team:{samples:people.length,mapped:mappings,apparentSideChanges:swaps,certified:false},modes:Object.fromEntries(Object.entries(modes).map(([name,m])=>[name,m.report])),points:[],fullMatchPass:false,limitations:['Only HOG player proposals and geometric virtual optics; identities and sensor coverage not certified.','No independent full point journal; no automatic FIP awards.','Source clock audio estimates are advisory.']};
 fs.writeFileSync(path.join(outDir,'full-replay-report.json'),JSON.stringify(report, null,2));console.log('FULL_REPLAY '+JSON.stringify({...report,modes:Object.fromEntries(Object.entries(report.modes).map(([k,v])=>[k,{...v,surfaceEvidence:v.surfaceEvidence.length,virtualContacts:v.virtualContacts.length}]))}));
}
main().catch(e=>{console.error(e);process.exitCode=1;});
