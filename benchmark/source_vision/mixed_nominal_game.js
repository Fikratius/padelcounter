'use strict';
// Selected development controls only, not a held-out game. Alternate
// two already-tested terminal patterns; no point outcomes passed to runtime.
const fs=require('node:fs'),assert=require('node:assert/strict');
const {createLiveRuntime}=require('../../engine/integration/live-runtime');
const {optics,projectFrame}=require('./optical_recovery_full');
const api=optics(),cs=api.makeSwoosh14(.12,25).map(c=>({...c,position:api.V(.015+(c.s===1?.06:0),c.position.y,c.position.z)}));
const ids={'П1':'1:0','П2':'1:1','Л1':'-1:0','Л2':'-1:1'};
const patterns=['net','bounce','net','bounce','net','net'];
const r=createLiveRuntime({automaticScore:true,doubleBounceScore:true,monoNetDrop:true,estimatedScoreConfig:{started:true,nearTeam:0},graphPeriod:1,graphPaths:1});
const updates=[],visibility=[];
for(let point=0;point<patterns.length;point++){
 const mode=patterns[point],base=point*4,vis={mode,source:0,mono:0,stereo:0,blind:0};
 for(let i=0;i<200;i++){
  const t=base+i*.02,d=i*.02-1.24;let p=null,s;
  if(mode==='net'){
   if(i>=10&&i<=19){s=1;p=[6,10+s*(4-8*(i*.02-.2)),1.2-4.905*(i*.02-.2)**2];}
   if(i>=45&&Math.abs(d)>=.055&&d<=.4){s=-1;p=[6+.3*d,10+s*(.0325+(d<0?-7*d:.7*d)),.68+(d<0?-.2:-.5)*d-4.905*d*d];if(p[2]<.0325)p=null;}
  }else{
   if(i>=10&&i<=19){s=1;p=[5,14-8*(i*.02-.2),1.2-4.905*(i*.02-.2)**2];}
   if(i>=45&&i<=54){s=-1;p=[5,6+8*(i*.02-.9),1.2-4.905*(i*.02-.9)**2];}
   if(i>=65&&i<=111){s=1;const d=i*.02-1.42,z=d<0?.0325-4*d-4.905*d*d:d<=.4?.0325+1.962*d-4.905*d*d:.0325+1.2*(d-.4)-4.905*(d-.4)**2;p=[5+.5*d,12+2*d,z];if(z<0)p=null;}
  }
  const rays=p?projectFrame(api,cs,p,{t,players:[],valid:false},t).qualified:[];
  if(p){vis.source++;vis.stereo+=+(rays.length===2);vis.mono+=+(rays.length===1);vis.blind+=+!rays.length;}
  const q=r.push({t,readyAt:t+.05,candidates:rays.map(c=>({...c,camera:ids[c.camera],observationId:t+'/'+c.camera,readyAt:t+.01}))});
  if(q.autoEstimate)updates.push({point:point+1,kind:q.autoEstimate.kind??'estimate',winnerSide:q.autoEstimate.winnerSide,reason:q.autoEstimate.reason,t:q.autoEstimate.t,readyAt:q.autoEstimate.readyAt,score:r.display().estimatedScore.displayPoints,games:r.display().estimatedScore.games});
 }
 visibility.push(vis);
}
const q=r.report(),summary={patterns,visibility,updates,counts:q.automaticScore.counts,display:q.display.estimatedScore,ordinary:q.display.ordinaryScore,limitations:['Selected deterministic fragments known to be observable, not a held-out match or generalization result.','Nominal projection, no actual camera pixels or people; initial team mapping given.','Two terminal patterns only; experimental estimate lane.']};
assert.equal(summary.counts.estimates,6);
assert.equal(summary.counts.reviews,0);
assert.equal(summary.counts.doubleBounceEstimates,2);
assert.equal(summary.counts.monoEstimates,4);
assert.deepEqual(updates.map(q=>q.score),[['0','15'],['15','15'],['15','30'],['30','30'],['30','40'],['0','0']]);
assert.deepEqual(summary.display.games,[0,1]);
assert.equal(summary.ordinary.pointCount,0);
fs.writeFileSync(process.argv[2],JSON.stringify(summary,null,2));console.log(JSON.stringify({updates,counts:summary.counts,display:summary.display}));
