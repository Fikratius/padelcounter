/* Diagnostic depth prior; not a 3D anatomical estimator. */
const BodyDepthLab = (function BodyDepthLab(B){
 const names=B.names,cams=B.cameras(),map=Object.fromEntries(cams.map(c=>[c.id,c]));
 const add=(a,b)=>a.map((v,i)=>v+b[i]),sub=(a,b)=>a.map((v,i)=>v-b[i]),mul=(a,k)=>a.map(v=>v*k),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),norm=a=>Math.hypot(...a);
 const median=a=>{if(!a.length)return null;const b=a.slice().sort((x,y)=>x-y),i=Math.floor(b.length/2);return b.length%2?b[i]:(b[i-1]+b[i])/2};
 const avg=a=>a.length?a.reduce((s,x)=>s+x,0)/a.length:null;
 function intersect(c,o,axis,value){const d=B.ray(c,o);if(Math.abs(d[axis])<1e-8)return null;const t=(value-c.origin[axis])/d[axis];return t>0?add(c.origin,mul(d,t)):null}
 function estimate(obs,method,assumedAnkle=.10){
   const all=Object.values(obs).flat(),sides=new Set(all.map(o=>map[o.id]?.side));if(sides.size!==1||!all.length||sides.has(undefined))return {joints:{},depth:null,source:"unavailable"};
   const side=[...sides][0];
   const candidates=[];
   if(method==="ground-plane"){for(const j of ["la","ra"])for(const o of obs[j]||[]){const c=map[o.id],p=intersect(c,o,2,assumedAnkle);if(p&&side*p[0]>=.2&&side*p[0]<=12)candidates.push(p[0]);}}
   else if(method==="stereo-median"){for(const j of names){const p=B.reconstruct(obs[j]||[],cams);if(p&&side*p.xyz[0]>=.2&&side*p.xyz[0]<=12)candidates.push(p.xyz[0]);}}
   else throw Error("Unknown method");
   if(!candidates.length)return {joints:{},depth:null,source:"unavailable"};
   const depth=median(candidates),joints={};
   for(const j of names){const points=(obs[j]||[]).flatMap(o=>{const p=intersect(map[o.id],o,0,depth);return p?[p]:[]});if(points.length)joints[j]={xyz:mul(points.reduce(add,[0,0,0]),1/points.length),source:"inferred",metricDepth:false};}
   return {joints,depth,source:method};
 }
 function angle(a,b,c){const u=sub(a,b),v=sub(c,b),l=norm(u)*norm(v);return l>1e-8?Math.acos(Math.max(-1,Math.min(1,dot(u,v)/l)))*180/Math.PI:null}
 function evalRows(samples,method,assumedAnkle){let n=0,ok=0;const errors=[],elbows=[];for(const row of samples){const e=estimate(row.observations,method,assumedAnkle);for(const j of names){n++;const p=e.joints[j];if(!p)continue;ok++;errors.push(norm(sub(p.xyz,row.reference[j])))}const js=["rs","re","rw"];if(js.every(j=>e.joints[j])){const a=angle(...js.map(j=>e.joints[j].xyz)),b=angle(...js.map(j=>row.reference[j]));if(a!==null&&b!==null)elbows.push(Math.abs(a-b))}}return {joints:n,coverage:ok/n,mpjpeM:avg(errors),elbowMaeDeg:avg(elbows),elbowSamples:elbows.length}}
 function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return (s+.5)/4294967296}}
 function run(){const rows=[];for(const drop of [0,.15])for(const d of [2,3,5,7,9,10]){const r=rng(12345+100+Math.round(drop*1000)+d),samples=[];for(const side of [-1,1])for(const y of [-3,0,3])for(let i=0;i<60;i++){const ref=B.reference(side,d,y,i);samples.push({reference:ref,observations:B.observe(ref,side,1,drop,r,cams)})}
 rows.push({distanceM:d,dropout:drop,raw:B.evaluate(samples,cams),stereoMedian:evalRows(samples,"stereo-median",.10),groundPlane:evalRows(samples,"ground-plane",.10),groundPlaneSensitivity:evalRows(samples,"ground-plane",.15)});
 }return {schema:"shadow-body-depth-lab/0.1",source:"synthetic",sigmaPx:1,assumedAnkleM:.10,sensitivityAnkleM:.15,limitations:["All synthetic ankles stationary at 0.07m; ground plane prior assumes grounded stance and is invalid for airborne or lifted feet.","Every output joint lies on a single depth plane; not true 3D articulation or acceptable coaching pose.","Oracle joint identity, no self-occlusion, no camera calibration error.","Errors conditional on coverage; never compare error alone."],rows}}
 return {estimate,run}
})(typeof module!=='undefined'?require('./human-benchmark.js'):HumanBenchmark);
if(typeof module!=='undefined'){module.exports=BodyDepthLab;if(require.main===module)console.log(JSON.stringify(BodyDepthLab.run(),null,2));}
