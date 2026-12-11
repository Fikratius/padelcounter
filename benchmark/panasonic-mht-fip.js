'use strict';
const fs=require('node:fs'),path=require('node:path'),{performance}=require('node:perf_hooks');
const {replayVerifiedPoint}=require('../engine/integration/mht-fip');
const root=path.resolve(process.argv[2]),output=path.resolve(process.argv[3]),ref=require(path.join(root,'real10/reference.json'));
const rows=[];
for(const id of [10,12,17,20]){
 const raw=require(path.join(root,'real13/stereo-'+id+'.json'));
 const frames=Object.entries(raw.obs).map(([k,candidates])=>({frame:+k,t:+k/50,candidates})).sort((a,b)=>a.t-b.t);
 const args={frames,coverageComplete:false};
 const r=replayVerifiedPoint(args);
 for(let i=0;i<50;i++)replayVerifiedPoint(args);
 const start=performance.now();for(let i=0;i<200;i++)replayVerifiedPoint(args);
 const meanMs=(performance.now()-start)/200;
 rows.push({id,frames:frames.length,near:r.points.filter(p=>Math.abs(p.t-ref[id].t)<=.5+1e-8).length,accepted:r.accepted,decision:r.decision,stats:r.stats,meanMs,meanUsPerFrame:meanMs*1000/frames.length});
}
fs.writeFileSync(output,JSON.stringify(rows,null,2)+'\n');console.log(JSON.stringify(rows,null,2));
