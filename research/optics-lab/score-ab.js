'use strict';
const {cameras,geom,classify,lens}=require('./sweep');
function apiFor(runtime,block,config){
 const hook=/setup\(true\);const tests=selfTests\(\);el\("tests"\)\.textContent=.*?;\nwindow.SWOOSH=/s;
 if(!hook.test(runtime)||!block.includes('(()=>{'))throw Error('stand extraction changed');
 const patched=runtime.replace('W=1280,H=800','W='+config.width+',H='+config.imageHeight).replace('TANH=Math.tan(55*RAD)','TANH=Math.tan('+config.hfov/2+'*RAD)');
 if(patched===runtime&&config.width!==1280)throw Error('resolution patch failed');
 const noop=()=>{},leaf=()=>({addEventListener:noop,style:{},classList:{add:noop,remove:noop,toggle:noop},getContext:()=>new Proxy({},{get:()=>noop}),querySelectorAll:()=>[],getBoundingClientRect:()=>({width:800,height:480})}),nodes=new Map();
 const document={getElementById(id){if(!nodes.has(id))nodes.set(id,leaf());return nodes.get(id)},querySelectorAll:()=>[],addEventListener:noop,createElement:leaf};
 return Function('document','window','requestAnimationFrame','cancelAnimationFrame',patched.replace(hook,'window.SWOOSH=')+block.slice(0,block.indexOf('(()=>{'))+'\nreturn {makeMatch,matchPeople,ballAt,hitsMesh,hitsPlayer,observe,judgeSwoosh11,stereo11,project};')(document,{},()=>1,noop);
}
function noise(f,n,c,axis){
 let x=Math.imul(f+1,0x9e3779b1)^Math.imul(n+1,0x85ebca6b)^Math.imul(c+1,0xc2b2ae35)^Math.imul(axis+1,0x27d4eb2d);
 x=Math.imul(x^(x>>>16),0x7feb352d);x=Math.imul(x^(x>>>15),0x846ca68b);return ((x^(x>>>16))>>>0)/4294967296-.5;
}
function makePackets(api,f,config,cs,fps,mode){
 const frames=[],l=lens(config.width,config.hfov);
 for(let i=0;i<=Math.floor(f.duration*fps+1e-8);i++){
  const t=i/fps,p=api.ballAt(f,t),observations=[];
  if(!p.hidden){
   const people=api.matchPeople(f,t),row={p,people,p0:api.ballAt(f,Math.max(0,t-.0005)),p1:api.ballAt(f,Math.min(f.duration,t+.0005))};
   for(const c of cs){
    if(c.s!==Math.sign(p.x))continue;
    let u,v;
    if(mode==='ideal'){
     const o=api.observe(c,p,people);if(!o.ok)continue;u=o.q.u*config.width;v=o.q.v*config.imageHeight;
    }else{
     const o=geom(api,c,row);if(!classify(o,l).qualified)continue;
     u=config.width/2+l.fx*o.h/o.d;v=config.imageHeight/2-l.fy*o.z/o.d;
     if(mode==='pixel-noise'){u+=noise(i,f.n,c.index,0);v+=noise(i,f.n,c.index,1);}
    }
    u=Math.round(u*8)/8;v=Math.round(v*8)/8;
    if(u>=0&&u<=config.width&&v>=0&&v<=config.imageHeight)observations.push({id:c.id,u,v});
   }
  }
  frames.push({t,observations});
 }
 return frames;
}
function run(runtime,block,geometryReport,seed=137,fps=120){
 const configs=geometryReport.validation.filter(x=>x.fps===120).map(({baseline,mountHeight,yaw,width,imageHeight,hfov})=>({baseline,mountHeight,yaw,width,imageHeight,hfov}));
 const rows=[];
 for(const config of configs){
  const api=apiFor(runtime,block,config),match=api.makeMatch(seed,1,'advantage'),cs=[...cameras(config,-1),...cameras(config,1)].map((c,index)=>({...c,index,id:'cam'+index}));
  for(const mode of ['ideal','pixel-clean','pixel-noise']){
   const counts={correct:0,wrongSide:0,wrongTime:0,unknown:0,frames:0,any:0,both:0,reconstructed:0};
   const points=[];
   for(const f of match.fixtures){
    const frames=makePackets(api,f,config,cs,fps,mode),d=api.judgeSwoosh11(frames,cs).decision??null;
    const expectedSide=f.winner===f.right?1:-1,expectedT=f.hit;
    let status='unknown';if(d)status=d.winnerSide!==expectedSide?'wrongSide':Math.abs(d.t-expectedT)>.75||!Number.isFinite(d.t)?'wrongTime':'correct';
    counts[status]++;counts.frames+=frames.length;counts.any+=frames.filter(f=>f.observations.length>0).length;counts.both+=frames.filter(f=>f.observations.length===2).length;counts.reconstructed+=api.stereo11(frames,cs).length;
    points.push({point:f.n,pattern:f.pattern,expectedSide,expectedT,predicted:d?{side:d.winnerSide,t:d.t,readyAt:d.readyAt,reason:d.reason}:null,status});
   }
   rows.push({config,seed,fps,mode,pointCount:match.fixtures.length,...counts,points});
  }
 }
 return {rows,limitations:['Legacy observation-only optical referee, not complete FIP or match state.','Ideal mode is original five-ray visibility with 1/8-pixel quantization.','Pixel modes gate each camera at 4 px, 3/5 rays, blur <= diameter; no stereo uncertainty threshold is applied before the legacy judge.','Noise is deterministic independent bounded +/-0.5 px before quantization, not a measured camera model.','No detector false positives, lighting, lens MTF, glass reflections, rolling shutter or actual image inference.','Correct = side and event time within 0.75 s of synthetic terminal label. One generated match only; no real scoring accuracy claim.']};
}
module.exports={run};
if(require.main===module){
 const fs=require('node:fs'),path=require('node:path'),root=path.resolve(__dirname,'../..');
 const read=p=>fs.readFileSync(path.join(root,p),'utf8');
 const result=run(read('src/blocks/01-runtime.js'),read('src/blocks/08-runtime.js'),JSON.parse(read('research/optics-lab/results.json')));
 fs.writeFileSync(process.argv[2]??'optics-score-results.json',JSON.stringify(result,null,2)+'\n');
 console.log('OPTICS_SCORE '+JSON.stringify(result.rows.map(({points,...x})=>x)));
}
