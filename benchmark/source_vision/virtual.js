'use strict';
const fs=require('node:fs'),path=require('node:path');
const {runSwoosh}=require('../../engine/index');
const root=path.resolve(__dirname,'../..'),read=p=>fs.readFileSync(path.join(root,p),'utf8'),json=p=>JSON.parse(read(p));
const [input,replayPath,out]=process.argv.slice(2);
const d=JSON.parse(fs.readFileSync(input,'utf8')),r=JSON.parse(fs.readFileSync(replayPath,'utf8'));
if(d.source!=='archived_native_pixel_candidates')throw Error('archive position clock required');
const positions=json('research/padelvic-pilot/real12/positions.json');
const noop=()=>{},nodes=new Map(),leaf=()=>({addEventListener:noop,style:{},classList:{add:noop,remove:noop,toggle:noop},getContext:()=>new Proxy({},{get:()=>noop}),querySelectorAll:()=>[],getBoundingClientRect:()=>({width:800,height:480})});
const document={getElementById(id){if(!nodes.has(id))nodes.set(id,leaf());return nodes.get(id)},querySelectorAll:()=>[],addEventListener:noop,createElement:leaf};
const runtime=read('src/blocks/01-runtime.js'),block=read('src/blocks/08-runtime.js'),layout=read('research/padelvic-pilot/real14/layout.js');
const hook=/setup\(true\);const tests=selfTests\(\);el\("tests"\)\.textContent=.*?;\nwindow.SWOOSH=/s;
if(!hook.test(runtime)||block.indexOf('(()=>{')<0)throw Error('legacy extraction changed');
const source=runtime.replace(hook,'window.SWOOSH=')+block.slice(0,block.indexOf('(()=>{'))+layout;
const api=Function('document','window','requestAnimationFrame','cancelAnimationFrame',source+'\nreturn {judgeSwoosh11,makeSwoosh14,normaliseObservation,stereo11,rallyPhaseBefore9,observe,V,W,H};')(document,{},()=>1,noop);
const cameras=api.makeSwoosh14(.12,25),optics={ray:api.normaliseObservation,judge:api.judgeSwoosh11,stereo:api.stereo11};
const rows=[];
for(const seg of d.segments){
 const s=r.rows.find(x=>x.id===seg.id),row={id:seg.id,frames:seg.frames.length,modes:{}};
 for(const mode of ['v2','adaptive','rate-aware']){
  const selected=new Map(s.modes[mode].provenance.filter(x=>x.source).map(x=>[x.p.frame,x.p]));
  let unknownPlayers=0,withPlayers=0,any=0,both=0;
  const frames=seg.frames.map(f=>{
   const p=selected.get(f.frame),ob=[];
   if(!p)return {t:f.t,observations:ob};
   const pos=positions[f.frame];
   if(!pos||pos.length<16||!pos.slice(8,16).every(Number.isFinite)){unknownPlayers++;return {t:f.t,observations:ob};}
   withPlayers++;
   const people=Array.from({length:4},(_,i)=>({x:pos[9+i*2]-10,y:pos[8+i*2]-5,r:.25,h:1.75}));
   const q=api.V(p.xyz[1]-10,p.xyz[0]-5,p.xyz[2]);
   for(const c of cameras.filter(c=>c.s===Math.sign(q.x))){
    const o=api.observe(c,q,people);if(o.ok)ob.push({id:c.id,u:Math.round(o.q.u*api.W*8)/8,v:Math.round(o.q.v*api.H*8)/8});
   }
   if(ob.length)any++;if(ob.length===2)both++;
   return {t:f.t,observations:ob};
  });
  const stereo=api.stereo11(frames,cameras),q=runSwoosh({frames,cameras,optics,mode,rallyActiveAt:t=>api.rallyPhaseBefore9(stereo,t)});
  row.modes[mode]={sourceSelected:selected.size,withPlayers,unknownPlayers,any,both,reconstructed:q.replay.tracked.filter(p=>p.observed).length,virtualMht:q.mht.length,legacyDecision:q.replay.legacy.decision??null,fip:q.fip.status,points:0};
 }
 rows.push(row);
}
const result={rows,limitations:['Approximate source-selected ball and historical player coordinates, including prior interpolation.','Only virtual geometric visibility; no pixel optics, detector, independent contact, or confirmed score.','Missing player positions produce no simulated scoring observations.']};
fs.writeFileSync(out,JSON.stringify(result,null,2));console.log('SOURCE_VIRTUAL '+JSON.stringify(result));
