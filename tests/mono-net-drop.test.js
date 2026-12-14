'use strict';
const assert=require('node:assert/strict');
const {fitMonoNetDrop}=require('../engine/vision/mono-net-drop');
const {optics,projectFrame}=require('../benchmark/source_vision/optical_recovery_full');
const api=optics();
function sample({mount=1,side=-1,x=6,mode='net',omit=-1}={}){
 const cs=api.makeSwoosh14(.12,25).map(c=>({...c,position:api.V(mount*(.015+(c.s===mount?.06:0)),c.position.y,c.position.z)}));
 const rows=[];
 for(let i=45;i<83;i++){
  const t=i*.02,d=t-1.24;if(Math.abs(d)<.055||d>.4||i===omit)continue;
  const p=[x+.3*d,10+side*(.0325+(d<0?-7*d:mode==='free'?-7*d:.7*d)),.68+(d<0?-.2:-.5)*d-4.905*d*d];
  if(p[2]<.0325||mode==='missing'&&d>0)continue;
  // Counterfactual ray observations (free arc may pass the plane; no
  // net collision simulated in this negative control).
  const rs=projectFrame(api,cs,p,{t,players:[],valid:false},t).qualified.map(r=>({...r,observationId:t+'/'+r.camera}));
  if(rs.length)rows.push({t,readyAt:t+.05,rs});
 }
 return {rows,fit:fitMonoNetDrop(rows)};
}
const p=sample();assert.equal(p.fit.hypotheses.length,1,JSON.stringify(p.fit.counts));
const h=p.fit.hypotheses[0];
assert.equal(h.conditionalWinnerSide,1);assert.equal(h.postFrames,4);assert.equal(h.projectedFloor.observed,false);
assert(h.projectedFloor.t-h.lastObserved<=.12);assert.equal(h.loo.length,4);assert.equal(h.scoreEligible,false);
assert.equal(sample({side:1}).fit.hypotheses.length,0);
assert.equal(sample({mode:'missing'}).fit.hypotheses.length,0);
assert.equal(sample({mode:'free'}).fit.hypotheses.length,0);
assert.equal(sample({omit:74}).fit.hypotheses.length,0);
const m=sample({mount:-1,side:1});console.log('mirrored mount',JSON.stringify({fits:m.fit.hypotheses.length,counts:m.fit.counts}));
console.log('Mono net drop: nominal rays, blind suffix, free flight, missing post frame, projected floor distinction passed');
