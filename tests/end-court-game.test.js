'use strict';
const assert=require('node:assert/strict');
const {estimateGame}=require('../engine/integration/end-court-game');
const {rearTurn,shortNetDrops,nearGlassTurn,attackThenReset}=require('../engine/vision/end-court');

function sample(types,offset=0){
 const rows=[],rear=[],audio=[];
 const end=offset+types.length*10;
 for(let f=0;f<types.length*300;f++){
  const t=offset+f/30, j=f%300, kind=types[Math.floor(f/300)],balls=[];
  const point=(x,y,n=14,u=110)=>balls.push([x,y,n,u,100,5000]);
  if(j===50)audio.push([t,9000]);
  if(j>=60&&j<=70)point(455,80+12*(j-60));
  if(kind==='glass'){
   if(j>=110&&j<=120)point(420,65+43*(j-110),100,95);
   if(j>=126&&j<=138)point(415,510-22*(j-126),70,95);
  }else if(kind!=='none'){
   if(j>=85&&j<=95)point(430,220-10*(j-85));
   if(j>=96&&j<=103)point(430,120+3*(j-95));
   if(kind==='resumed'&&j>=120&&j<=130)point(455,70+14*(j-120));
  }
  rows.push([t,[0,0,0,0],[0,0,0,0,0,0,0,0,1200,1200],balls]);
  rear.push([t,[]]);
 }
 return {schema:'court-pixels-v1',preset:'dark-court-end-16x9',start:offset,end,
  midX:460,netY:116,featureWidth:960,mask:[0,0,.301,.235],rows,rear,audio};
}
const input=sample(['net','glass','glass','glass','glass']);
const run=(d,nearTeam=0,allowLowConfidence=true)=>estimateGame(d,{nearTeam,allowLowConfidence});
const g=run(input);
assert.deepEqual(g.rallies.map(r=>r.winnerSide),[1,-1,-1,-1,-1]);
assert(g.complete);
assert.deepEqual(g.estimatedScore.games,[1,0]);
assert.equal(g.ordinaryPointCount,0);
assert.equal(g.officialPoints,null);
assert.equal(g.scoreEligible,false);
assert.deepEqual(run(input,1).estimatedScore.games,[0,1]);
assert.equal(run(input,0,false).estimatedScore.pointCount,1);
assert.deepEqual(run(sample(['net','glass'],119)).rallies.map(p=>p.winnerSide),[1,-1]);
const gap=run(sample(['net','none','glass']));
assert.equal(gap.estimatedScore.pointCount,1);
assert.equal(gap.estimatedScore.status,'review');
assert.equal(gap.estimatedScore.pendingIds.length,2);
assert.equal(run(sample(['resumed'])).rallies[0].winnerSide,null);
assert.equal(run({...input,audio:[]}).rallies.length,0);
const audioPrefixes=Array.from({length:input.end},(_,i)=>[i+1,input.audio.filter(([t])=>t<i+1)]);
const replay=run({...input,audio:[],audioPrefixes});
assert.equal(replay.complete,true);
assert.deepEqual(replay.rallies.map(p=>p.winnerSide),g.rallies.map(p=>p.winnerSide));
assert.ok(replay.rallies[0].readyAt<replay.rallies[1].start);
assert.throws(()=>run({...input,audioPrefixes:[[input.end,[[input.end+1,5000]]]]}));
assert.throws(()=>run({...input,mask:[0,0,0,0]}));
assert.throws(()=>estimateGame(input));
assert.throws(()=>run({...input,rear:[]}));
assert.throws(()=>run({...input,rows:[...input.rows].reverse()}));
const court=sample(['net']);
const falling=court.rows.slice(85,104);
assert.equal(shortNetDrops(falling,116)[0].winnerSide,1);
const reverse=structuredClone(falling);
for(const row of reverse.slice(0,11))row[3][0][1]=240-row[3][0][1];
assert.equal(shortNetDrops(reverse,116)[0].winnerSide,-1);
const shot={direction:-1,a:{t:1},b:{t:1.5,y:5},dy:-160};
const descent=Array.from({length:10},(_,i)=>[2+i/30,[[810-2*i,4+14*i,95,16]]]);
assert.equal(rearTurn(shot,descent),null);
const seam=descent.concat(Array.from({length:6},(_,i)=>[2+(10+i)/30,[[794+2*i,123-6*i,95,16]]]));
assert.equal(rearTurn(shot,seam).reason,'near_lob_seam_turn');
const side=descent.slice(0,6).map(([t,[[x,y,d,n]]],i)=>[t,[[x-2*i,y,d,n]]])
 .concat([[2.2,[[797,83,100,19]]],[2+7/30,[[810,91,100,19]]]]);
assert.equal(rearTurn(shot,side).reason,'near_lob_side_wall_first');
assert.equal(nearGlassTurn(shot,[]),null);
assert.equal(attackThenReset({speed:100},[],court),null);
console.log('end-court: mixed game, clock shift, missing evidence, net, wall, continuation, side mapping and isolation passed');
