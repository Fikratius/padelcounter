'use strict';
// Separates anonymous player identity from the current pairing and half.
// A formation change is advisory: never resets or modifies an official score.
function normalize(formation){
 if(!Array.isArray(formation)||formation.length!==2||formation.some(a=>!Array.isArray(a)||a.length!==2||a.some(x=>typeof x!=='string'||!x)))return null;
 const f=formation.map(a=>a.slice().sort());
 return new Set(f.flat()).size===4?f:null;
}
const key=f=>f.map(a=>a.join('/')).sort().join('|');
function createFormationEpochs({minSamples=3,maxGap=150}={}){
 let last=-Infinity,current=null,pending=null;
 const events=[];
 function push({t,formation}){
  if(!Number.isFinite(t)||t<=last)throw Error('invalid formation clock');
  last=t;const f=normalize(formation);
  if(!f){if(pending&&t-pending.last>maxGap)pending=null;return;}
  const pair=key(f),near=f[0].join('/');
  if(current&&pair===current.pair&&near===current.near){current.last=t;pending=null;return;}
  if(!pending||pending.pair!==pair||pending.near!==near||t-pending.last>maxGap)pending={pair,near,formation:f,first:t,last:t,count:1};
  else{pending.last=t;pending.count++;}
  if(pending.count<minSamples)return;
  const type=!current?'initial_formation_candidate':pair===current.pair?'side_change_candidate':'pair_reconfiguration_candidate';
  events.push({kind:type,t:pending.first,readyAt:t,lastPriorObservation:current?.last??null,formation:f,previousFormation:current?.formation??null,samples:pending.count,confirmed:false,identityCertified:false,scoreEligible:false,resetScore:false});
  current={...pending};pending=null;
 }
 return {push,report:()=>({events:JSON.parse(JSON.stringify(events)),current:current?.formation??null,pending:pending?.formation??null,scoreEligible:false,officialScore:null})};
}
module.exports={createFormationEpochs,normalize};
