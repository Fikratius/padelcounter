'use strict';
const fs=require('node:fs');
const {createPoseSwing}=require('../../engine/vision/pose-swing');
function run(input,out){
 const source=JSON.parse(fs.readFileSync(input)),windows=[];
 for(const w of source.windows){
  const swing=createPoseSwing();
  for(const r of w.rows)swing.push({t:r.t,readyAt:r.t+.1,samples:r.poses.map(p=>({...p,t:r.t,readyAt:r.t+.1,camera:'panasonic',observed:true}))});
  const events=swing.report().events;
  const proximity=w.rows.filter(r=>r.ballUV&&r.rackets.some(p=>p.score>=.3&&p.distancePx<=4&&p.wristDistancePx!==null&&p.wristDistancePx<=10)).map(r=>({t:r.t,associatedSwing:events.some(e=>r.t>=e.t-.04&&r.t<=e.end+.08&&r.rackets.some(p=>p.wristTracklet===e.tracklet&&p.distancePx<=4)),confirmed:false}));
  windows.push({id:w.id,frames:w.frames,events,proximity,scoreEligible:false});
  console.log(w.id,JSON.stringify({events,proximity}));
 }
 fs.writeFileSync(out,JSON.stringify({windows,scoreEligible:false,limitations:['Pose swing thresholds tested on nominated development clips, no independent validation set.','Only external Panasonic image plane; torso normalization does not give 3D velocities.','Pose inference timing assumed 100ms; actual product latency unknown.','Proximity and motion are cues, not verified contact.']},null,2));
}
run(...process.argv.slice(2));
