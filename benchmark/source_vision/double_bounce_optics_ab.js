'use strict';
// Same authored movement, ideal bearings versus nominal projection.
// This tests the new scoring bridge without pretending simulated pixels
// are camera recordings or these fragments a continuous real game.
const fs=require('node:fs');
const {createLiveRuntime}=require('../../engine/integration/live-runtime');
const {camerasForMount}=require('../../engine/vision/observability');
const {optics,projectFrame}=require('./optical_recovery_full');
const api=optics(),cs=api.makeSwoosh14(.12,25).map(c=>({...c,position:api.V(.015+(c.s===1?.06:0),c.position.y,c.position.z)}));
const rig=camerasForMount(1),ids={'П1':'1:0','П2':'1:1','Л1':'-1:0','Л2':'-1:1'};
function run(mode,receivingSide,xc,mixedBounceScore=false){
 const r=createLiveRuntime({automaticScore:true,doubleBounceScore:true,mixedBounceScore,monoNetDrop:true,estimatedScoreConfig:{started:true,nearTeam:0},graphPeriod:1,graphPaths:1});
 const updates=[],visible={source:0,mono:0,stereo:0,blind:0,nearFloor:0,nearFloorStereo:0};
 for(let i=0;i<200;i++){
  const t=i*.02;let p=null,s=receivingSide;
  if(i>=10&&i<=19){s=receivingSide;p=[xc,10+s*(4-8*(t-.2)),1.2-4.905*(t-.2)**2];}
  if(i>=45&&i<=54){s=-receivingSide;p=[xc,10+s*(4-8*(t-.9)),1.2-4.905*(t-.9)**2];}
  if(i>=65&&i<=111){s=receivingSide;const d=t-1.42,z=d<0?.0325-4*d-4.905*d*d:d<=.4?.0325+1.962*d-4.905*d*d:.0325+1.2*(d-.4)-4.905*(d-.4)**2;p=[xc+.5*d,10+s*(2+2*d),z];if(z<0)p=null;}
  let candidates=[];
  if(p){
   visible.source++;
   candidates=mode==='ideal'?rig.filter(c=>c.side===s).map(c=>({camera:c.id,side:c.side,origin:c.o,direction:[p[1]-10-c.o[0],p[0]-5-c.o[1],p[2]-c.o[2]],angularSigma:.0001,provenance:'input_ray'})):projectFrame(api,cs,p,{t,players:[],valid:false},t).qualified.map(c=>({...c,camera:ids[c.camera]}));
   visible.stereo+=+(candidates.length===2);visible.mono+=+(candidates.length===1);visible.blind+=+!candidates.length;
   if(i>=65&&p[2]<=.12){visible.nearFloor++;visible.nearFloorStereo+=+(candidates.length===2);}
  }
  const q=r.push({t,readyAt:t+.05,candidates:candidates.map(c=>({...c,observationId:t+'/'+c.camera,readyAt:t+.01}))});
  if(q.autoEstimate)updates.push({kind:q.autoEstimate.kind??'estimate',winnerSide:q.autoEstimate.winnerSide,reason:q.autoEstimate.reason,t:q.autoEstimate.t,score:r.display().estimatedScore.displayPoints});
 }
 const q=r.report();
 return {mode,mixedBounceScore,receivingSide,xc,visible,updates,counts:q.automaticScore.counts,bounce:q.terminalBounce.counts,mixedBounce:q.mixedBounce?.counts??null,display:q.display.estimatedScore};
}
const rows=[];
for(const side of [-1,1])for(const x of [3.5,4,5,6,6.5])for(const mode of ['ideal','qualified'])rows.push(run(mode,side,x));
for(const side of [-1,1])for(const x of [3.5,4,5,6,6.5])rows.push(run('qualified',side,x,true));
const summary={rows,idealCorrect:rows.filter(q=>q.mode==='ideal'&&q.updates.some(e=>e.winnerSide===-q.receivingSide)).length,qualifiedCorrect:rows.filter(q=>q.mode==='qualified'&&!q.mixedBounceScore&&q.updates.some(e=>e.winnerSide===-q.receivingSide)).length,mixedCorrect:rows.filter(q=>q.mixedBounceScore&&q.updates.some(e=>e.winnerSide===-q.receivingSide)).length,limitations:['Deterministic authored fragments at five x positions on both halves; no true image detector or people.','Same nominal one-sided geometry, partial visibility and pixel gate.','Only estimated score, not ordinary or strict referee.']};
fs.writeFileSync(process.argv[2],JSON.stringify(summary,null,2));console.log(JSON.stringify({idealCorrect:summary.idealCorrect,qualifiedCorrect:summary.qualifiedCorrect,mixedCorrect:summary.mixedCorrect,qualified:rows.filter(q=>q.mode==='qualified').map(q=>({side:q.receivingSide,x:q.xc,visible:q.visible,bounce:q.bounce.doubleBounce,awards:q.display.pointCount}))}));
