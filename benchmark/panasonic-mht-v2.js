// node benchmark/panasonic-mht-v2.js ARCHIVE_PILOT OUTPUT
const fs=require('node:fs'),path=require('node:path'),{performance}=require('node:perf_hooks'),{trackHypothesesV2}=require('../engine/vision/mht-v2');
if(process.argv.length<4)throw Error('provide archive directory and output');
const root=path.resolve(process.argv[2]),ref=require(path.join(root,'real10/reference.json')),rows=[];
for(const id of [10,12,17,20]){
 const raw=require(path.join(root,'real13/stereo-'+id+'.json')),frames=Object.entries(raw.obs).map(([k,candidates])=>({frame:+k,t:+k/50,candidates})).sort((a,b)=>a.t-b.t);
 const r=trackHypothesesV2(frames),a=performance.now();
 for(let i=0;i<100;i++)trackHypothesesV2(frames);
 rows.push({id,...r,near:r.decisions.filter(x=>Math.abs(x.t-ref[id].t)<=.5+1e-8).length,ms:(performance.now()-a)/100});
}
fs.writeFileSync(process.argv[3],JSON.stringify(rows,null,2));
console.log(rows.map(({decisions,...r})=>r));
