'use strict';
const {standAPI,geom,classify}=require('./sweep');
const {pair,cfg,id}=require('./asymmetric');
const {triangulate}=require('../../engine/vision/tracker');
const {createMHT}=require('../../engine/vision/mht-v2');
const vec=p=>[p.x,p.y,p.z];
const error=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]));
function noise(frame,point,camera,axis){
 let x=Math.imul(frame+1,0x9e3779b1)^Math.imul(point+1,0x85ebca6b)^Math.imul(camera+1,0xc2b2ae35)^Math.imul(axis+1,0x27d4eb2d);
 x=Math.imul(x^(x>>>16),0x7feb352d);x=Math.imul(x^(x>>>15),0x846ca68b);
 return 2*((x^(x>>>16))>>>0)/4294967296-1;
}
function ray(c,o,i,f,amp){
 const l=c.lens,qu=x=>Math.round(x*8)/8;
 const u=qu(l.width/2+l.fx*o.h/o.d+amp*noise(i,f,c.index,0)),v=qu(l.imageHeight/2-l.fy*o.z/o.d+amp*noise(i,f,c.index,1));
 if(u<0||u>l.width||v<0||v>l.imageHeight)return null;
 const h=(u-l.width/2)/l.fx,z=(l.imageHeight/2-v)/l.fy;
 return {camera:c.id,origin:vec(c.position),direction:[c.forward.x+h*c.right.x,c.forward.y+h*c.right.y,z],angularSigma:Math.max(.5,amp/Math.sqrt(3))/Math.min(l.fx,l.fy)};
}
function stats(){return {total:0,nearTotal:0,farTotal:0,endTotal:0,accepted:0,within10cm:0,within25cm:0,nearWithin25cm:0,farWithin25cm:0,endWithin25cm:0,errors:[]};}
function denominator(s,r){s.total++;s.nearTotal+=+r.net;s.farTotal+=+r.far;s.endTotal+=+r.end;}
function observe(s,r,p){
 const d=error(p,vec(r.p));s.errors.push(d);s.accepted++;s.within10cm+=+(d<=.1);s.within25cm+=+(d<=.25);
 if(d<=.25){s.nearWithin25cm+=+r.net;s.farWithin25cm+=+r.far;s.endWithin25cm+=+r.end;}
}
function finish(s){
 const a=s.errors.sort((x,y)=>x-y),q=p=>a.length?a[Math.floor((a.length-1)*p)]:null;
 const {errors,...r}=s;
 return {...r,acceptancePct:100*r.accepted/r.total,within25Pct:100*r.within25cm/r.total,near25Pct:100*r.nearWithin25cm/r.nearTotal,far25Pct:100*r.farWithin25cm/r.farTotal,end25Pct:100*r.endWithin25cm/r.endTotal,p50m:q(.5),p95m:q(.95)};
}
function run(runtime,seed=137,fps=120){
 const api=standAPI(runtime),match=api.makeMatch(seed,1,'advantage'),configs=[
 cfg(.12,1280,110,25,1280,110,25),cfg(.3,2560,110,0,2560,110,0),cfg(.3,2560,110,0,2560,90,0),cfg(.3,3840,130,0,3840,130,0),cfg(.3,3840,130,0,3840,110,0),cfg(.3,1280,110,0,3840,110,0)];
 const out=[];
 for(const c of configs){
  const cams={1:pair(c,1).map((x,i)=>({...x,index:i+2})),'-1':pair(c,-1).map((x,i)=>({...x,index:i}))};
  for(const amp of [.5,1.5]){
   const raw=stats(),mht=stats();let peak=0;
   for(const f of match.fixtures){
    const tracker=createMHT(),truth=new Map();
    for(let i=0;i<=Math.floor(f.duration*fps+1e-8);i++){
     const t=i/fps,p=api.ballAt(f,t),candidates=[];
     if(!p.hidden){
      const r={p,people:api.matchPeople(f,t),p0:api.ballAt(f,Math.max(0,t-.0005)),p1:api.ballAt(f,Math.min(f.duration,t+.0005)),net:Math.abs(p.x)<=1,far:Math.abs(p.x)>=7,end:Math.abs(t-f.hit)<=.025+1e-9};
      truth.set(i,r);denominator(raw,r);denominator(mht,r);
      const sensorSide=p.x>=0?1:-1;
      const rays=cams[sensorSide].flatMap(cam=>{const o=geom(api,cam,r);if(!classify(o,cam.lens).qualified)return [];const v=ray(cam,o,i,f.n,amp);return v?[v]:[];});
      const q=triangulate(rays);
      if(q&&Math.sign(q.position[0])===sensorSide){
       observe(raw,r,q.position);
       candidates.push({xyz:[q.position[1]+5,q.position[0]+10,q.position[2]],sep:q.gap,score:.95,smooth:2,sigma:q.sigma});
      }
     }
     const d=tracker.step({t,frame:i,candidates});
     if(d&&truth.has(d.frame))observe(mht,truth.get(d.frame),[d.xyz[1]-10,d.xyz[0]-5,d.xyz[2]]);
    }
    peak=Math.max(peak,tracker.stats().peak);
   }
   out.push({id:id(c),config:c,noiseBoundPx:amp,seed,fps,points:match.fixtures.length,raw:finish(raw),mht:finish(mht),peak});
  }
 }
 return {rows:out,limitations:['Synthetic positions and occlusion, no image detector; each camera emits at most one true-center observation plus bounded pixel noise. No false candidates.','Actual current triangulate and MHT V2 modules; nominal pixel sigma max(.5,noiseBound/sqrt(3)), default maxSigma=.35m.','Synthetic same-side sensor selection from truth at generation boundary; reconstructed point must agree with camera-side sign (not reference coordinate).','MHT gets constant .95 score, smooth=2 compatibility gate; does not consume covariance. MHT outputs measured delayed candidates, not filtered/interpolated positions.','All visible-ball frame timestamps are denominator, including no observations and end-of-clip delay. Error quantiles conditional on returned positions, not all frames.','One previously used synthetic match, no full FIP scoring or real hardware verification.']};
}
module.exports={run};
if(require.main===module){
 const fs=require('node:fs'),path=require('node:path');
 const r=run(fs.readFileSync(path.resolve(__dirname,'../../src/blocks/01-runtime.js'),'utf8'));
 fs.writeFileSync(process.argv[2]??'noise-results.json',JSON.stringify(r,null,2)+'\n');
 console.log('OPTICS_NOISE '+JSON.stringify(r.rows.map(x=>({id:x.id,noise:x.noiseBoundPx,raw:x.raw,mht:x.mht}))));
}
