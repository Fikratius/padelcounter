'use strict';
const fs=require('node:fs'),path=require('node:path');
const {predictMatch}=require('./predict-match');
const dir=process.argv[2],r=JSON.parse(fs.readFileSync(path.join(dir,'external-video-report.json'),'utf8'));
for(const row of r.sources){
 if(row.status!=='decoded_2d_unvalidated')continue;
 const d=JSON.parse(fs.readFileSync(path.join(dir,row.id+'-2d.json'),'utf8'));
 // Uncalibrated 2D observations are intentionally not turned into fictitious 3D.
 // This is a safe rejection smoke test, not scoring or tracking validation.
 const frames=d.frames.map(f=>({t:f.t,frame:f.frame,candidates:[]}));
 const pred=predictMatch({matchId:row.id,clockId:'sample-seconds',coordinateSystem:'physical-side-not-team',duration:row.durationSeconds,segments:[{id:1,start:0,end:row.durationSeconds,frames}]});
 row.standGate={inputFrames:frames.length,points:pred.points.length,status:pred.diagnostics[0].status,reason:'uncalibrated_single_view',fullMatchEligible:false};
 fs.writeFileSync(path.join(dir,row.id+'-predictions.json'),JSON.stringify(pred,null,2));
}
fs.writeFileSync(path.join(dir,'external-video-report.json'),JSON.stringify(r,null,2));
console.log('EXTERNAL_STAND '+JSON.stringify(r));
