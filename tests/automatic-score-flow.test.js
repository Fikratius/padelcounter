'use strict';
const assert=require('node:assert/strict');
const {createLiveRuntime}=require('../engine/integration/live-runtime');
const {camerasForMount}=require('../engine/vision/observability');
const rig=camerasForMount(1);
function test(missingFloor=false,loserSides=[-1,-1,-1,-1]){
 const r=createLiveRuntime({automaticScore:true,estimatedScoreConfig:{started:true,nearTeam:0},graphPeriod:1,graphPaths:1});
 let updates=[];
 for(let point=0;point<loserSides.length;point++){
  const base=point*4,loser=loserSides[point];
  // Opposite-half inward flight, followed by final near-side inward
  // approach and net arrest; ideal synthetic bearings, not image pixels.
  for(let i=0;i<200;i++){
   const t=base+i*.02,d=i*.02-1.24;
   let p=null,s=loser;
   if(i>=10&&i<=19){s=-loser;p=[6,10+s*(4-8*(i*.02-.2)),1.2-.5*9.81*(i*.02-.2)**2];}
   if(i>=45&&Math.abs(d)>=.055&&d<=.4){
    s=loser;p=[6+.3*d,10+s*(.0325+(d<0?-7*d:.7*d)),.68+(d<0?-.2:-.5)*d-4.905*d*d];
    if(p[2]<.0325||(missingFloor===true||missingFloor===point)&&d>.23)p=null;
   }
   const candidates=p?rig.filter(c=>c.side===s).map(c=>({camera:c.id,side:c.side,origin:c.o,direction:[p[1]-10-c.o[0],p[0]-5-c.o[1],p[2]-c.o[2]],angularSigma:.0005,observationId:t+'/'+c.id,provenance:'input_ray',readyAt:t+.01})):[];
   const q=r.push({t,readyAt:t+.05,candidates});
   if(q.autoEstimate&&q.autoEstimate.kind!=='review')updates.push({winner:q.autoEstimate.winnerSide,display:r.display().estimatedScore.displayPoints,games:r.display().estimatedScore.games,pointCount:r.display().estimatedScore.pointCount});
  }
 }
 return {updates,report:r.report()};
}
const q=test();
console.log(JSON.stringify({updates:q.updates,auto:q.report.automaticScore.counts,seg:q.report.segmentation.counts}));
assert.equal(q.updates.length,4);
assert.deepEqual(q.updates.map(u=>u.display),[['0','15'],['0','30'],['0','40'],['0','0']]);
assert.deepEqual(q.updates.at(-1).games,[0,1]);
assert.equal(q.report.display.ordinaryScore.pointCount,0);
const missing=test(true);assert.equal(missing.updates.length,0);
assert(missing.report.automaticScore.counts.reviews>0);
assert.equal(missing.report.display.estimatedScore.stale,true);
console.log('Synthetic observation-to-estimated-display game: four points, missing floor veto, ordinary score untouched');

const mixed=test(false,[-1,1,-1,1,-1,-1]);
assert.deepEqual(mixed.updates.map(u=>u.display),[['0','15'],['15','15'],['15','30'],['30','30'],['30','40'],['0','0']]);
assert.deepEqual(mixed.updates.at(-1).games,[0,1]);
assert.equal(mixed.report.automaticScore.counts.reviews,0);
const interrupted=test(1,[-1,1,-1,-1]);
assert.equal(interrupted.report.display.estimatedScore.stale,true);
assert.equal(interrupted.report.display.estimatedScore.pointCount,1);
assert.deepEqual(interrupted.report.display.estimatedScore.displayPoints,['0','15']);
console.log('Mixed six-point game and missing-middle-point freeze passed');

// An active candidate must not time out during a supported long flight
// sequence simply because no new opposite-side departure is recognized.
{
 const {createAutomaticScoreFlow}=require('../engine/integration/automatic-score-flow');
 const flow=createAutomaticScoreFlow();
 for(let i=0;i<=300;i++){
  const t=i*.02,p=[5+1.5*Math.sin(2*t),14+1.5*Math.cos(2*t),1.2];
  const candidates=rig.filter(c=>c.side===1).map(c=>({camera:c.id,side:c.side,origin:c.o,direction:[p[1]-10-c.o[0],p[0]-5-c.o[1],p[2]-c.o[2]],angularSigma:.0005,observationId:t+'/'+c.id,provenance:'input_ray',readyAt:t+.01}));
  const cues=i===0?[{kind:'rally_start_candidate',reason:'opposing_inward_flights',id:'s',attemptId:'long',t,readyAt:t+.01},{kind:'exchange_candidate',id:'e',attemptId:'long',t,readyAt:t+.01,departures:[{side:1}]}]:[];
  flow.push({t,readyAt:t+.05,candidates},cues);
 }
 assert.equal(flow.report().counts.reviews,0);
 assert.equal(flow.report().counts.estimates,0);
 for(let i=301;i<=480;i++)flow.push({t:i*.02,readyAt:i*.02+.05,candidates:[]});
 assert.equal(flow.report().counts.reviews,1);
 console.log('Active exchange stays open on direct moving evidence; genuine observation gap leads to review, not an award');
}

// Short measured mono continuation uses an unchanged stereo anchor.
// After 220ms even a perfectly compatible bearing cannot prolong it.
{
 const {createAutomaticScoreFlow}=require('../engine/integration/automatic-score-flow');
 function run(displaced=false){
  const flow=createAutomaticScoreFlow();
  for(let i=0;i<30;i++){
   const t=i*.02,p=[5.7+.3*t,14+4*t,2+1.5*t-4.905*t*t];
   let candidates=(i<=3?rig.filter(c=>c.side===1):rig.filter(c=>c.side===1).slice(0,1)).map(c=>({camera:c.id,side:c.side,origin:c.o,direction:[p[1]-10-c.o[0],p[0]-5-c.o[1]+(displaced&&i>3?1:0),p[2]-c.o[2]],angularSigma:.0001,observationId:t+'/'+c.id,provenance:'input_ray',readyAt:t+.01}));
   const cues=i===0?[{kind:'rally_start_candidate',reason:'opposing_inward_flights',id:'s',attemptId:'mono',t,readyAt:t+.01},{kind:'exchange_candidate',id:'e',attemptId:'mono',t,readyAt:t+.01,departures:[{side:1}]}]:[];
   flow.push({t,readyAt:t+.05,candidates},cues);
  }
  return flow.report();
 }
 const good=run(),bad=run(true);
 assert.equal(good.counts.monoContinuationFrames,11);
 assert.equal(good.counts.estimates,0);
 assert.equal(bad.counts.monoContinuationFrames,0);
 console.log('Anchored mono continuation: 11 fresh frames, stale anchor and displaced bearings rejected');
}

// A tracked serve can cross the net before segmentation sees the return.
// The return must open the same exchange as it would without the serve cue.
{
 const {createRallySegmentation}=require('../engine/integration/rally-segmentation');
 const {createAutomaticScoreFlow}=require('../engine/integration/automatic-score-flow');
 function replay(withServe,changeAttempt=false){
  const seg=createRallySegmentation(),flow=createAutomaticScoreFlow();
  for(const [t,y] of [[.04,3],[.09,3.8],[.14,4.6],[.48,9.3],[.54,9.8],[.59,10.4],[.64,11.2],[1,15],[1.05,14.4],[1.1,13.8],[1.5,6],[1.55,6.6],[1.6,7.2]]){
   const f={t,readyAt:t+.1,selected:{observed:true,sigma:.02,xyz:[3,y,.9],observationIds:[t+'/a',t+'/b'],trackId:1},
    serveCue:withServe&&t===.04?{kind:'serve_departure_candidate',t:0,side:-1,readyAt:.12}:null};
   const events=seg.push(f);
   flow.push(f,events.map(e=>changeAttempt&&e.kind==='exchange_candidate'?{...e,attemptId:'other'}:e));
   if(t<1.1)assert.equal(flow.report().counts.exchangeStarts,0,'a crossing alone cannot open an exchange');
  }
  assert.equal(seg.report().counts.rally_start_candidate,1);
  assert.equal(seg.report().counts.exchange_candidate,2);
  assert.equal(flow.report().counts.estimates,0);
  return flow.report().counts.exchangeStarts;
 }
 assert.equal(replay(false),1);
 assert.equal(replay(true),1);
 assert.equal(replay(true,true),0);
}

// Successful optical estimates close only their matching advisory attempts.
{
 const q=test(false,[-1,1,-1,1,-1,-1]);
 assert.equal(q.report.segmentation.counts.outcome_linked_candidate,6);
 assert.equal(q.report.segmentation.attempts.filter(a=>a.estimatedOutcome).length,6);
 assert.equal(q.report.display.ordinaryScore.pointCount,0);
 console.log('Outcome feedback closes six matching advisory attempts, not the verified lane');
}
