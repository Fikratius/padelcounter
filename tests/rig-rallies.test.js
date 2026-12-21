'use strict';
const assert=require('node:assert/strict');
const {createRigRallies}=require('../benchmark/source_vision/rig_rallies');
const {createSensor}=require('../benchmark/source_vision/rig_sensor');
const {audit}=require('../benchmark/source_vision/rig_audit');
function play(mountSide,edit=()=>{}){
 const sensor=createSensor({mountSide}),detector=createRigRallies({mountSide});
 for(let tick=0;tick<150;tick++){
  const xyz=tick>=8&&tick<=12?[3.5,16,.7]:tick>=40&&tick<=44?[6.6,6,.8]:null;
  const {frame}=sensor.step({tick,t:tick/50,xyz,peopleXY:[[3.3,17.4],[7,13],[7.3,2],[2,5]]});
  edit(frame);
  detector.push(frame);
 }
 const r=detector.report();
 assert.equal(r.officialScore,null);
 assert.equal(r.confirmedPoints,0);
 return r;
}
for(const side of [1,-1]){
 const r=play(side);
 assert.equal(r.serves.length,1);
 assert.equal(r.serves[0].scoreEligible,false);
 assert.equal(r.serves[0].gaps[0].winnerSide,null);
 assert.equal(r.open,r.serves[0].id);
 assert.equal(play(side,f=>{f.players=null;}).serves.length,0);
 assert.equal(play(side,f=>{f.candidates=f.candidates.filter(c=>c.side===1);}).serves.length,0);
 assert.equal(play(side,f=>{for(const c of f.candidates)c.provenance='source';}).counts.invalidRays,20);
 assert.equal(play(side,f=>{for(const c of f.candidates)c.readyAt=f.readyAt+.01;}).counts.invalidRays,20);
 assert.equal(play(side,f=>{if(f.candidates.length)f.candidates[1]=f.candidates[0];}).counts.ambiguousFrames,10);
 assert.equal(play(side,f=>{f.candidates=[];f.winnerSide=1;f.xyz=[3,16,.8];}).serves.length,0);
}
assert.throws(()=>createRigRallies({mountSide:0}));
const rows=Array.from({length:75},(_,i)=>[1.26+i*.02,null,[],{}]);
const refs=[{id:1,start:1,end:2}];
assert.equal(audit(rows,[{t:1.04}],refs).windows[0].possibleServe,1.04);
assert.equal(audit(rows,[{t:1.04},{t:1.2}],refs).windows[0].possibleServe,null);
assert.throws(()=>audit(rows.slice(1),[],refs));
console.log('Rig replay: advisory serves, missing inputs, ambiguous and late rays, endpoint windows passed');
