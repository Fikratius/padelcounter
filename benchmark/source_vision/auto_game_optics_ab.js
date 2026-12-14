'use strict';
// Same authored trajectories, same inference, different observation
// availability. Synthetic scene is a control, not a physical recording.
const fs=require('node:fs');
const {createLiveRuntime}=require('../../engine/integration/live-runtime');
const {camerasForMount}=require('../../engine/vision/observability');
const {optics,projectFrame}=require('./optical_recovery_full');
const api=optics(),cs=api.makeSwoosh14(.12,25).map(c=>({...c,position:api.V(.015+(c.s===1?.06:0),c.position.y,c.position.z)}));
const rig=camerasForMount(1),ids={'П1':'1:0','П2':'1:1','Л1':'-1:0','Л2':'-1:1'};
function run(mode,monoNetDrop=false){
 const r=createLiveRuntime({automaticScore:true,monoNetDrop,estimatedScoreConfig:{started:true,nearTeam:0},graphPeriod:1,graphPaths:1});
 const updates=[],observability={sourceFrames:0,monoFrames:0,stereoFrames:0,blindFrames:0,nearFloorFrames:0,nearFloorRayFrames:0};
 for(let point=0;point<6;point++){
  const base=point*4,loser=[-1,1,-1,1,-1,-1][point];
  for(let i=0;i<200;i++){
   const t=base+i*.02,d=i*.02-1.24;
   let p=null,s=loser;
   if(i>=10&&i<=19){s=-loser;p=[6,10+s*(4-8*(i*.02-.2)),1.2-.5*9.81*(i*.02-.2)**2];}
   if(i>=45&&Math.abs(d)>=.055&&d<=.4){
    s=loser;p=[6+.3*d,10+s*(.0325+(d<0?-7*d:.7*d)),.68+(d<0?-.2:-.5)*d-4.905*d*d];
    if(p[2]<.0325)p=null;
   }
   let candidates=[];
   if(p){
    observability.sourceFrames++;
    if(mode==='ideal_bearings')candidates=rig.filter(c=>c.side===s).map(c=>({camera:c.id,side:c.side,origin:c.o,direction:[p[1]-10-c.o[0],p[0]-5-c.o[1],p[2]-c.o[2]],angularSigma:.0005,provenance:'input_ray'}));
    else candidates=projectFrame(api,cs,p,{t,players:[],valid:false},t).qualified.map(c=>({...c,camera:ids[c.camera]}));
    if(p[2]<=.12&&d>0){observability.nearFloorFrames++;observability.nearFloorRayFrames+=+!!candidates.length;}
    observability.monoFrames+=+(candidates.length===1);observability.stereoFrames+=+(candidates.length===2);observability.blindFrames+=+!candidates.length;
   }
   const q=r.push({t,readyAt:t+.05,candidates:candidates.map(c=>({...c,observationId:t+'/'+c.camera,readyAt:t+.01}))});
   if(q.autoEstimate)updates.push({kind:q.autoEstimate.kind??'estimate',winnerSide:q.autoEstimate.winnerSide,reason:q.autoEstimate.reason,t:q.autoEstimate.t,readyAt:q.autoEstimate.readyAt,score:r.display().estimatedScore.displayPoints,games:r.display().estimatedScore.games});
  }
 }
 const q=r.report();
 return {mode,monoNetDrop,observability,updates,counts:q.automaticScore.counts,segmentation:q.segmentation.counts,display:q.display.estimatedScore};
}
const result={ideal:run('ideal_bearings'),qualified:run('qualified_nominal_optics'),mono:run('qualified_nominal_optics',true),limitations:['Same synthetic fragmented motions with known initial team mapping.','Qualified lane models FOV, mesh, pixel size and partial ball, no players or real detector.','No complete physical hardware validation.']};
fs.writeFileSync(process.argv[2],JSON.stringify(result,null,2));console.log(JSON.stringify(result));
