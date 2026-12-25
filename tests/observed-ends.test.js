'use strict';
const assert=require('node:assert/strict');
const {createEstimatedScoreboard}=require('../engine/integration/basic-scoreboard');
const {createLiveRuntime}=require('../engine/integration/live-runtime');

// Vary position, appearance and array order. No player or team labels are
// required. IDs below are supplied only for duplicate-input controls.
function tracks(near,t){
 const players=Array.from({length:4},(_,i)=>{
  const side=Number(i>=2)===near?-1:1;
  return {xy:[(i%2?7:3)+.1*Math.sin(t+i),10+side*(4.5+.15*Math.cos(t+i))],
   observed:true,side,appearance:[0,1,2,3].map(j=>Number(i===j)+.012*Math.sin(i+t+j))};
 });
 const k=Math.round(t*5)%4;
 return {t,readyAt:t+.01,players:[...players.slice(k),...players.slice(0,k)]};
}
function watch(b,near,t,n=6,edit=p=>p,step=.2){
 for(let i=0;i<n;i++){
  const u=t+i*step;
  b.observePlayers(edit(tracks(near,u)),u,u+.03);
 }
}
const setup=(nearTeam=0,autoChangeEnds=true)=>createEstimatedScoreboard({started:true,autoChangeEnds,nearTeam});
const point=(t,winnerSide=-1)=>({id:'p'+t,ballId:'b'+t,t,readyAt:t+.1,reason:'net',proof:['ray'+t],winnerSide});
function game(b,side=-1){
 for(let t=2;t<6;t++)b.submitEstimate(point(t,side));
 assert.equal(b.snapshot().status,'await_side_map');
}
const maps=b=>b.journal().filter(e=>e.kind==='side_map');
for(const near of [0,1])for(const side of [-1,1]){
 const b=setup(near);
 watch(b,near,0);
 assert.equal(b.snapshot().endObserver.bound,true);
 game(b,side);
 watch(b,near,6); // A rule transition alone cannot assign the players.
 assert.equal(b.snapshot().nearTeam,null);
 watch(b,1-near,9,4);
 assert.equal(maps(b).length,0);
 watch(b,1-near,9.8,6);
 assert.equal(maps(b).length,1);
 const [e]=maps(b);
 assert.equal(e.source,'player_appearance');
 assert.equal(e.afterPoint,'p5');
 assert(e.samples>=3&&e.firstSample>5.1&&e.t-e.firstSample>=.35);
 assert.equal(e.confirmed,false);
 assert.equal(e.scoreEligible,false);
 assert.equal(e.nearTeam,1-near);
 assert.equal(b.snapshot().pointCount,4);
 assert.equal(b.snapshot().endObserver.changes,1);
 assert.equal(b.snapshot().endObserver.identity.identityCertified,false);
 const next=b.submitEstimate(point(12,-side));
 assert.equal(next.pointCount,5);
 assert.equal(next.pointResults[4].team,next.pointResults[3].team);
 assert.equal(next.pointResults[4].team,side===-1?near:1-near);
}
const mutatePlayers=fn=>p=>({...p,players:p.players.map(fn)});
const bad={
 partial:p=>({...p,players:p.players.slice(1)}),
 missing:mutatePlayers(q=>({...q,appearance:undefined})),
 duplicatedAppearance:mutatePlayers(q=>({...q,appearance:[1,0,0,0]})),
 unknown:mutatePlayers(q=>({...q,observed:false})),
 predicted:mutatePlayers(q=>({...q,predicted:true})),
 interpolated:mutatePlayers(q=>({...q,interpolated:true})),
 badCoords:mutatePlayers(q=>({...q,xy:[NaN,q.xy[1]]})),
 atNet:mutatePlayers(q=>({...q,xy:[q.xy[0],10+.3*q.side]})),
 wrongSide:mutatePlayers(q=>({...q,side:-q.side})),
 duplicatePlayer:mutatePlayers(q=>({...q,id:'repeated'})),
 duplicateTracklet:mutatePlayers(q=>({...q,trackletId:'same'})),
 duplicateFrameObservation:mutatePlayers(q=>({...q,observationId:'same'})),
 reusedObservation:mutatePlayers(q=>({...q,observationId:'same-'+q.appearance.findIndex(x=>x>.9)})),
 packetPredicted:p=>({...p,predicted:true}),
 packetInterpolated:p=>({...p,interpolated:true}),
 stale:p=>({...p,t:p.t-.4}),
 future:p=>({...p,t:p.t+.01}),
 unavailable:p=>({...p,readyAt:p.t+.1}),
 reversed:p=>({...p,readyAt:p.t-.1}),
 repeatedTime:p=>({...p,t:7,readyAt:7.01})
};
for(const [name,edit] of Object.entries(bad)){
 const b=setup();
 watch(b,0,0);
 game(b);
 watch(b,1,7,7,edit);
 assert.equal(maps(b).length,0,name);
 assert.equal(b.snapshot().status,'await_side_map',name);
 assert.equal(b.snapshot().pointCount,4,name);
}
{
 const b=setup();
 watch(b,0,0,8,bad.duplicatedAppearance);
 assert.equal(b.snapshot().endObserver.bound,false);
 game(b);
 watch(b,1,7,12);
 assert.equal(maps(b).length,0); // No retrospective binding.
}
{
 const b=setup();
 watch(b,0,0);
 game(b);
 watch(b,1,7,4);
 watch(b,1,8.6,4);
 assert.equal(maps(b).length,0); // Do not combine short runs across a gap.
 watch(b,1,9.4,1,bad.partial);
 watch(b,1,9.6,4);
 assert.equal(maps(b).length,0);
 watch(b,1,10.4,3);
 assert.equal(maps(b).length,1);
}
{
 const b=setup();
 watch(b,0,0);
 b.submitEstimate(point(2));
 watch(b,1,5);
 assert.equal(b.snapshot().reason,'unexpected_observed_side_change');
 assert.equal(b.submitEstimate(point(7)).pointCount,1);
 assert.equal(maps(b).length,0);
}
{
 // Late repair completes the game before a previously queued stale
 // command. Chronological replay must not retain the original near team.
 const b=setup();
 watch(b,0,0);
 for(let t=2;t<=4;t++)b.submitEstimate(point(t));
 b.markGap(point(5));
 b.submitSideMap({id:'stale-map',nearTeam:0,t:6,readyAt:6.1});
 b.submitEstimate({...point(5),readyAt:7});
 assert.equal(b.snapshot().reason,'unexpected_estimated_side_change');
 assert.equal(b.snapshot().nearTeam,null);
 assert.equal(b.snapshot().pointCount,4);
}
{
 const b=setup(0,false);
 watch(b,0,0);game(b);watch(b,1,7);
 assert.equal(b.snapshot().status,'await_side_map');
 assert.equal(maps(b).length,0);
}
{
 const r=createLiveRuntime({userGameStartRequired:true,automaticScore:true,estimatedScoreConfig:{started:false,autoChangeEnds:true}});
 const send=(t,players,estimate)=>r.push({t,readyAt:t+.03,players,candidates:[],estimate});
 for(let i=0;i<6;i++)send(i/5,tracks(1,i/5));
 r.startGame({id:'start',t:2,readyAt:2,firstServerSide:-1});
 for(let i=0;i<6;i++)send(2+i/5,tracks(0,2+i/5));
 for(let t=4;t<8;t++)send(t,undefined,{...point(t),readyAt:t+.02});
 for(let i=0;i<6;i++)send(9+i/5,tracks(1,9+i/5));
 const d=r.display();
 assert.equal(d.estimatedScore.nearTeam,1);
 assert.equal(d.estimatedScore.endObserver.changes,1);
 assert.equal(d.estimatedScore.pointCount,4);
 assert.equal(d.estimatedScore.confirmed,false);
 assert.equal(d.ordinaryScore.pointCount,0);
 assert.equal(r.report().verifiedPoints,0);
 assert.equal(d.points,null);
}
console.log('Observed ends: 4 team/side combinations, '+Object.keys(bad).length+' rejected input types, gap recovery, replay, opt-in and score isolation passed');
