'use strict';
const assert=require('node:assert/strict');
const {createSourceAudit}=require('../engine/integration/contact-verification');
function run({gap=1,change=false,invalid=false,enabled=true}={}){
 const audit=createSourceAudit({allowSingleMissing:enabled});
 for(let i=0;i<7+gap;i++){
  const t=1+(i-3-gap)*.02,d=t-1;
  let p=null;
  if(i<2||i>=2+gap){
   p={source:'two_source_rays',xyz:[4+2*d,14+d,.0325+(d<0?-5:3)*d-.5*9.81*d*d],a:[100+i,200],b:[300+i,400],frame:i,gopro_frame:i+100,sep:.01,clockResidual:0,angle:.2,trackIds:[1,change&&i>=2+gap?3:2]};
  }else if(invalid)p={source:'invalid'};
  audit.push({frame:i,t,modes:{'rate-aware':{source:p?{p}:null}}});
 }
 return audit.report();
}
assert.equal(run().bridgedMissing,1);
assert.equal(run({enabled:false}).bridgedMissing,0);
assert.equal(run({gap:2}).bridgedMissing,0);
assert.equal(run({change:true}).bridgedMissing,0);
assert.equal(run({invalid:true}).bridgedMissing,0);
assert.equal(run().verifiedContacts,0);
console.log('Source gap audit: six checks passed');
