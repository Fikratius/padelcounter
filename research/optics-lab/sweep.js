'use strict';
// Hardware geometry lab. No generated point winner enters any observation metric.
function standAPI(runtime){
 const hook=/setup\(true\);const tests=selfTests\(\);el\("tests"\)\.textContent=.*?;\nwindow.SWOOSH=/s;
 if(!hook.test(runtime))throw Error('stand extraction changed');
 const noop=()=>{},leaf=()=>({addEventListener:noop,style:{},classList:{add:noop,remove:noop,toggle:noop},getContext:()=>new Proxy({},{get:()=>noop}),querySelectorAll:()=>[],getBoundingClientRect:()=>({width:800,height:480})}),nodes=new Map();
 const document={getElementById(id){if(!nodes.has(id))nodes.set(id,leaf());return nodes.get(id)},querySelectorAll:()=>[],addEventListener:noop,createElement:leaf};
 return Function('document','window','requestAnimationFrame','cancelAnimationFrame',runtime.replace(hook,'window.SWOOSH=')+'\nreturn {makeMatch,matchPeople,ballAt,hitsMesh,hitsPlayer};')(document,{},()=>1,noop);
}
const R=.0325,deg=Math.PI/180;
const V=(x,y,z)=>({x,y,z}),dot=(a,b)=>a.x*b.x+a.y*b.y+a.z*b.z,sub=(a,b)=>V(a.x-b.x,a.y-b.y,a.z-b.z),norm=p=>Math.hypot(p.x,p.y,p.z);
function samples(api,seed,fps,exposure=.001){
 const m=api.makeMatch(seed,1,'advantage'),rows=[];
 for(const f of m.fixtures)for(let i=0;i<=Math.floor(f.duration*fps+1e-8);i++){
   const t=i/fps,p=api.ballAt(f,t);
   if(p.hidden)continue;
   rows.push({p,p0:api.ballAt(f,Math.max(0,t-exposure/2)),p1:api.ballAt(f,Math.min(f.duration,t+exposure/2)),people:api.matchPeople(f,t),terminal:Math.abs(t-f.hit)<=.025+1e-9,far:Math.abs(p.x)>=7,net:Math.abs(p.x)<=1});
 }
 return {rows,points:m.fixtures.length,seed,fps,exposure};
}
function cameras(g,side){
 return [-1,1].map(k=>{
  const a=g.yaw*deg,forward=V(side*Math.cos(a),k*Math.sin(a),0);
  return {s:side,position:V(-side*.045,k*g.baseline/2,g.mountHeight),forward,right:V(-forward.y,forward.x,0)};
 });
}
function local(c,p){const v=sub(p,c.position);return {d:dot(v,c.forward),h:dot(v,c.right),z:v.z,range:norm(v),vec:v};}
function geom(api,c,row){
 const q=local(c,row.p);if(q.d<=.045)return null;
 const r=c.right,k=R*.69,p=row.p;let visible=0,net=0,body=0;
 for(const s of [p,V(p.x+r.x*k,p.y+r.y*k,p.z),V(p.x-r.x*k,p.y-r.y*k,p.z),V(p.x,p.y,p.z+k),V(p.x,p.y,p.z-k)]){
  if(api.hitsMesh(c,s))net++;else if(api.hitsPlayer(c,s,row.people))body++;else visible++;
 }
 const a=row.p0.hidden?null:local(c,row.p0),b=row.p1.hidden?null:local(c,row.p1);
 const blur=a&&b&&a.d>.045&&b.d>.045?[b.h/b.d-a.h/a.d,b.z/b.d-a.z/a.d]:null;
 return {...q,visible,net,body,blur};
}
function classify(o,l){
 if(!o||Math.abs(o.h/o.d)>l.tanH||Math.abs(o.z/o.d)>l.tanV)return {inFrame:false,visible:false,qualified:false};
 const px=2*R*Math.min(l.fx,l.fy)/o.d,blur=o.blur?Math.hypot(o.blur[0]*l.fx,o.blur[1]*l.fy):null;
 return {inFrame:true,visible:o.visible>0,qualified:o.visible>=3&&px>=4&&blur!==null&&blur<=px,px,blur};
}
function lens(width,hfov){const imageHeight=width*5/8,tanH=Math.tan(hfov*deg/2),tanV=1;return {width,imageHeight,hfov,vfov:90,tanH,tanV,fx:width/(2*tanH),fy:imageHeight/2};}
function sinAngle(a,b){
 if(!a||!b)return 0;const u=a.vec,v=b.vec;
 return Math.hypot(u.y*v.z-u.z*v.y,u.z*v.x-u.x*v.z,u.x*v.y-u.y*v.x)/(a.range*b.range);
}
function uncertainty(a,b,l,angle){return angle>0?Math.hypot(a.range,b.range)*.5/Math.min(l.fx,l.fy)/angle:Infinity;}
const metrics=()=>({total:0,any:0,both:0,qualifiedAny:0,qualifiedBoth:0,usableStereo:0,terminalTotal:0,terminalUsable:0,farTotal:0,farUsable:0,netTotal:0,netUsable:0,neitherInFrame:0,blockedBoth:0,angleRejected:0,sigmaRejected:0,pixelBlurRejected:0});
function add(m,row,a,b,l,angle,x,y){
 m.total++;m.any+=+(x.visible||y.visible);m.both+=+(x.visible&&y.visible);m.qualifiedAny+=+(x.qualified||y.qualified);m.qualifiedBoth+=+(x.qualified&&y.qualified);
 const sigma=uncertainty(a,b,l,angle),good=x.qualified&&y.qualified&&angle>=.015&&sigma<=.25;
 m.usableStereo+=+good;
 if(row.terminal){m.terminalTotal++;m.terminalUsable+=+good;}
 if(row.far){m.farTotal++;m.farUsable+=+good;}
 if(row.net){m.netTotal++;m.netUsable+=+good;}
 if(!x.inFrame&&!y.inFrame)m.neitherInFrame++;else if(x.inFrame&&y.inFrame&&!x.visible&&!y.visible)m.blockedBoth++;
 if(x.visible&&y.visible){if(!x.qualified||!y.qualified)m.pixelBlurRejected++;else if(angle<.015)m.angleRejected++;else if(sigma>.25)m.sigmaRejected++;}
}
function sweep(api,s,geometries,lenses){
 const output=[];
 for(const g of geometries){
  const cams={1:cameras(g,1),'-1':cameras(g,-1)},ms=lenses.map(()=>metrics());
  for(const row of s.rows){
   const [c,d]=cams[row.p.x>=0?1:-1],a=geom(api,c,row),b=geom(api,d,row),angle=sinAngle(a,b);
   for(let j=0;j<lenses.length;j++){const l=lenses[j],x=classify(a,l),y=classify(b,l);add(ms[j],row,a,b,l,angle,x,y);}
  }
  for(let j=0;j<lenses.length;j++){
   const {width,imageHeight,hfov,vfov}=lenses[j],m=ms[j];
   output.push({...g,width,imageHeight,hfov,vfov,...m,usablePct:100*m.usableStereo/m.total,terminalPct:m.terminalTotal?100*m.terminalUsable/m.terminalTotal:null,farPct:m.farTotal?100*m.farUsable/m.farTotal:null,netPct:m.netTotal?100*m.netUsable/m.netTotal:null});
  }
 }
 return output;
}
function run(runtime){
 const api=standAPI(runtime),s=samples(api,42,20),gs=[],ls=[];
 for(const baseline of [.12,.2,.3,.4])for(const mountHeight of [.60,.76,.82])for(const yaw of [0,14,25])gs.push({baseline,mountHeight,yaw});
 for(const width of [1280,2560,3840])for(const fov of [90,110,130,150])ls.push(lens(width,fov));
 const rows=sweep(api,s,gs,ls),rank=(a,b)=>b.usablePct-a.usablePct||b.terminalPct-a.terminalPct;
 const base=rows.find(x=>x.baseline===.12&&x.mountHeight===.76&&x.yaw===25&&x.width===1280&&x.hfov===110);
 const bestByWidth=[1280,2560,3840].map(width=>rows.filter(x=>x.width===width).sort(rank)[0]);
 const select=[base,...bestByWidth,rows.filter(x=>x.baseline<=.20&&x.width===2560).sort(rank)[0]];
 const configs=[...new Map(select.map(x=>[[x.baseline,x.mountHeight,x.yaw,x.width,x.hfov].join('/'),x])).values()];
 const validation=[];
 for(const fps of [60,120,240]){
  const v=samples(api,137,fps);
  for(const c of configs){
   const result=sweep(api,v,[{baseline:c.baseline,mountHeight:c.mountHeight,yaw:c.yaw}],[lens(c.width,c.hfov)])[0];
   validation.push({...result,seed:137,fps,exposure:v.exposure,points:v.points,rawMonoMBps:4*c.width*c.imageHeight*fps/1e6});
  }
 }
 const short=samples(api,137,120,.0005),exposureCheck=configs.map(c=>({...sweep(api,short,[{baseline:c.baseline,mountHeight:c.mountHeight,yaw:c.yaw}],[lens(c.width,c.hfov)])[0],seed:137,fps:120,exposure:.0005}));
 return {search:{seed:s.seed,fps:s.fps,points:s.points,frames:s.rows.length,exposure:s.exposure,configurations:rows.length,baseline:base,bestByWidth,top10:rows.slice().sort(rank).slice(0,10),rows},validation,exposureCheck,limitations:['Synthetic stand trajectories and simplified player cylinders; no image inference or actual sensor data.','One same-side stereo pair only; net uses existing five-ray mesh approximation.','Rectilinear independent H/V FOV, vertical fixed 90 degrees; no fisheye, lens MTF, exposure noise or reflections.','4 px, 3/5 visible rays, blur <= diameter, angular sigma .5 pixel, stereo angle >=.015 rad and sigma <=.25 m are provisional thresholds.','Usable stereo is a physical proxy, not measured recall or scoring accuracy.','Search at 20 Hz and validation on different synthetic seed, not independent real match.','Terminal coverage counts sampled frames within 25 ms of generated end, not detected points.','Raw bandwidth assumes four 8-bit monochrome cameras, no transport overhead.']};
}
module.exports={run,lens,uncertainty,sinAngle,samples,sweep,standAPI,cameras,geom,classify};
if(typeof require!=='undefined'&&require.main===module){
 const fs=require('node:fs'),path=require('node:path');
 const result=run(fs.readFileSync(path.resolve(__dirname,'../../src/blocks/01-runtime.js'),'utf8'));
 fs.writeFileSync(process.argv[2]??'optics-lab-results.json',JSON.stringify(result,null,2)+'\n');
 console.log('OPTICS_LAB '+JSON.stringify({search:{seed:result.search.seed,frames:result.search.frames,points:result.search.points,configurations:result.search.configurations,baseline:result.search.baseline,bestByWidth:result.search.bestByWidth},validation:result.validation,exposureCheck:result.exposureCheck}));
}
