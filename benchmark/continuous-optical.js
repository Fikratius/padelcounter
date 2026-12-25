'use strict';
// A controlled optical stress test, not a recording or certified referee.
// No verdicts, game boundaries, team labels or true positions of the ball
// are delivered to the live runtime. Only one START for the entire stream.
const {createLiveRuntime}=require('../engine/integration/live-runtime');
const {evaluateMatch}=require('./match-benchmark');
const {createHash}=require('node:crypto');

const {random,motion,pixels,schedule,frames}=require('../engine/vision/optical-fixture');
function run({seed=77,quantum=.125,hz=50,limit=Infinity,autoChangeEnds=true,robust=false,mountSide=1,drop=0}={}){
 const runtime=createLiveRuntime({automaticScore:true,userGameStartRequired:true,graphPaths:1,graphPeriod:1,
  mountSide,doubleBounceScore:true,robustBounce:robust,estimatedScoreConfig:{autoChangeEnds,started:false,nearTeam:null}});
 runtime.startGame({id:'start',firstServerSide:-1,t:0,readyAt:0});
 const hash=createHash('sha256'),fixture=schedule(),truth=[],assigned=[];
 let frame=0;
 for(const f of frames({seed,quantum,hz,limit,mountSide,drop},p=>truth.push(p))){
  hash.update(JSON.stringify(f));
  const res=runtime.push(f);
  if(res.autoEstimate&&res.autoEstimate.winnerSide)assigned.push(res.autoEstimate);
  frame++;
 }
 const q=runtime.report(),board=q.display.estimatedScore,header={matchId:'synthetic-volley',clockId:'s',coordinateSystem:'stable-team',rules:{format:'advantage',setsToWin:2}};
 // No coverage certificate for a virtual fixture. Match only after replay.
 const pred={...header,points:board.pointResults.map(({t,readyAt,team})=>({t,readyAt,team})),complete:board.status==='finished'};
 const reference={...header,points:truth,complete:truth.length===fixture.length};
 const e=evaluateMatch(reference,pred,{tolerance:.085});
 const raw=evaluateMatch({...reference,coordinateSystem:'physical-side-not-team',points:truth.map(({t,team},i)=>({t,winnerSide:team===fixture[i].near?-1:1}))},
  {...pred,coordinateSystem:'physical-side-not-team',points:assigned},{tolerance:.085});
 return {seed,quantum,hz,drop,mountSide,autoChangeEnds,robust,frames:frame,sha256:hash.digest('hex'),synthetic:true,certified:false,
  counts:e.counts,physicalSides:raw.counts,rawErrors:raw.rows.filter(x=>x.status!=='correct').map(r=>r.reference.t),
  expected:e.score.reference?.setScores,sets:board.setScores,status:board.status,reason:board.reason,changes:board.endObserver?.changes,
  starts:q.automaticScore.counts.exchangeStarts,bounce:q.terminalBounce.counts.doubleBounce,rayFits:q.measuredFloor?.counts,reviews:q.automaticScore.reviews.slice(0,3),
  strict:q.verifiedPoints,ordinary:q.display.ordinaryScore.pointCount};
}
if(require.main===module)console.log(JSON.stringify(run(JSON.parse(process.argv[2]||'{}')),null,2));
module.exports={run,schedule,motion,pixels,random};
