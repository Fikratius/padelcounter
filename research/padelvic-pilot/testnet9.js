const assert=require('node:assert/strict'), vm=require('vm'), fs=require('fs');
const {make,ctx,data}=require('./packets9.js');
const run=ctx.window.SWOOSH.refereeObservationOnly;
const {cams,packets}=make(data,'mesh');
let passed=0;
function test(name,fn){fn();passed++;console.log('PASS',name);}
const F=keep=>packets.map(f=>keep(f)?f:{...f,observations:[]});
const award=(p=packets,c=cams)=>run(p,c).decision;
test('V8 awards distant team from the net-side modeled observations',()=>{const r=award();assert.equal(r.kind,'net');assert.equal(r.winnerSide,1);assert.equal(r.readyAt,37);assert.equal(r.monoFrames,3);});
test('Causal boundary: no score before 37.00 s; prefixes through 37.00 s suffice',()=>{assert.equal(award(packets.filter(f=>f.t<37)),null);assert.equal(award(packets.filter(f=>f.t<=37)).winnerSide,1);});
test('Obstruction or missing frames alone do not award',()=>assert.equal(award(F(f=>f.t<36.9)),null));
test('Removing just the final confirming frame abstains',()=>assert.equal(award(F(f=>f.t!==37)),null));
test('Unknown serve phase does not award',()=>{const r=run(packets.filter(f=>f.t>=36.1),cams);assert.equal(r.decision,null);assert.equal(r.netPhaseUnconfirmed,true);});
test('Mono without stereo approach does not award',()=>assert.equal(award(packets.map(f=>({...f,observations:f.observations.filter(o=>o.id==='Л1')}))),null));
test('Contradictory observation beyond net vetoes',()=>{
 const r=award(packets.map(f=>f.t===36.96?{...f,observations:[...f.observations,{id:'П1',u:300,v:370}]}:f));assert.equal(r,null);
});
test('Stable high tracking on same side without vertical drop is not a net loss',()=>{
 const r=award(packets.map(f=>f.t>=36.9?{...f,observations:f.observations.map(o=>({...o,v:330}))}:f));assert.equal(r,null);
});
test('Alternate lens layout abstains when it cannot see falling ball',()=>{
 const a=make(data,'face');assert.equal(award(a.packets,a.cams),null);
});
test('Loss clipping does not depend on hand-labeled result',()=>{
 const d=JSON.parse(JSON.stringify(data));d.manualReview={2:{winner:'wrong source'}};d.rallies=[];
 const a=make(d,'mesh');assert.equal(award(a.packets,a.cams).winnerSide,1);
});
test('Reflecting both halves reflects award side',()=>{
 const d=JSON.parse(JSON.stringify(data));for(const q of d.tracks)q.xyz[1]=20-q.xyz[1];
 for(const p of Object.values(d.positions))for(let i=0;i<4;i++)p[9+2*i]=20-p[9+2*i];
 const a=make(d,'mesh');assert.equal(award(a.packets,a.cams)?.winnerSide,-1);
});
test('Sync sensitivity is surfaced: shifts by one source frame abstain',()=>{
 for(const i of [0,2]){const a=make(JSON.parse(fs.readFileSync('track'+i+'.json')),'mesh');assert.equal(award(a.packets,a.cams),null);}
});
test('The 20-window audit contains only this decision and no new unverified awards',()=>{
 const all=JSON.parse(fs.readFileSync('audit9.json'));
 assert.equal(all.length,20);
 const done=all.flatMap(a=>Object.entries(a.scenarios).filter(([_,v])=>v.decision).map(([m,v])=>[a.id,m,v.decision.kind]));
 assert.deepEqual(done,[[2,'mesh','net']]);
});
console.log(passed+' net tests');
