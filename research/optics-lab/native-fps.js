'use strict';
const {standAPI,samples}=require('./sweep');
const {geometry,noisy}=require('./camera-model-ab');
function run(runtime,catalog,previous){
 const api=standAPI(runtime),rows=[];
 for(const m of catalog.filter(m=>m.fps>120)){
  const s=samples(api,137,m.fps);
  for(const baseline of [.3,.4]){
   const c=previous.validation.find(r=>r.id===m.id&&r.baseline===baseline);
   if(!c)throw Error('missing selected geometry');
   const g={baseline,mountHeight:c.mountHeight,yaw:c.yaw};
   rows.push({...geometry(api,s,m,g,c.hfov),model:m.name,points:s.points,rawMono8MBps:4*m.w*m.h*m.fps/1e6,noise:[.5,1.5].map(a=>noisy(api,s,m,g,c.hfov,a))});
  }
 }
 return {rows,limitations:['Actual listed nominal full-frame fps, simulated timestamps only. Same optical conditions, no real sensor or bandwidth proof.','Per-frame accuracy and geometry not scoring accuracy; camera throughput and latency not simulated.','Previously selected geometry held fixed; compare against 120 fps rows in camera-model-results.json.']};
}
module.exports={run};
if(require.main===module){
 const fs=require('node:fs'),path=require('node:path');
 const read=p=>fs.readFileSync(path.resolve(__dirname,p),'utf8');
 const r=run(read('../../src/blocks/01-runtime.js'),JSON.parse(read('camera-catalog.json')),JSON.parse(read('camera-model-results.json')));
 fs.writeFileSync(process.argv[2]??'native-fps-results.json',JSON.stringify(r,null,2)+'\n');
 console.log('NATIVE_FPS '+JSON.stringify(r.rows.map(x=>({id:x.id,fps:x.fps,base:x.baseline,noise:x.noise}))));
}
