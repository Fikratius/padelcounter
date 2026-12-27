'use strict';
// Opt-in double-bounce estimator. Two measured bearings can be informative
// even when triangulation of a single frame has high depth uncertainty.
// Search only around an observed reversal in elevation on the SAME lens.
// No interpolation, synthetic witnesses or permission to credit a point.
const {valid}=require('./ray-flight');
const {fitBounce,joinBounces}=require('./mixed-bounce-fit');

function valley(rows,i) {
  const at=rows[i];
  for(const r of at.rs){
    const z=r.direction[2]/Math.hypot(...r.direction);
    if(z>=0)continue;
    let left=0,right=0;
    for(let j=0;j<rows.length;j++){
      const q=rows[j].rs.find(s=>s.camera===r.camera);
      if(!q)continue;
      const dt=rows[j].t-at.t;
      const dz=q.direction[2]/Math.hypot(...q.direction)-z;
      if(dz < -1e-7) { left=right=0;break; }
      if(dz>Math.max(.003,3*r.angularSigma)){
        if(dt<-.025)left++;
        if(dt>.025)right++;
      }
    }
    if(left>=2&&right>=2)return true;
  }
  return false;
}

function createMeasuredFloor({recoverGaps=false}={}){
  let bridge=null;
  let rows=[],last=-Infinity,previous=null,scanTime=-Infinity,lastHit=-Infinity;
  const counts={scans:0,bounces:0,doubleBounce:0,breaks:0};
  function clear(){rows=[];previous=null;bridge=null;counts.breaks++;}
  function push(f){
    if(!Number.isFinite(f.t)||f.t<=last||!Number.isFinite(f.readyAt)||f.readyAt<f.t)
      throw Error('invalid measured floor clock');
    last=f.t;
    const rs=(f.candidates??[]).filter(r=>valid(r)&&r.provenance==='input_ray'&&!r.predicted&&!r.interpolated&&r.observed!==false&&
       Number.isFinite(r.readyAt)&&r.readyAt>=f.t&&r.readyAt<=f.readyAt);
    // Retain the previous impact briefly while waiting for the returning
    // stereo anchors. fitBounce still requires uninterrupted local support.
    if(rows.length&&f.t-rows.at(-1).t>(recoverGaps ? .12+1e-8 : .065)) clear();
    if(rs.length!==(f.candidates??[]).length){clear();return null;}
    if(!rs.length)return null;
    if(rs.length>2||new Set(rs.map(r=>r.camera)).size!==rs.length||new Set(rs.map(r=>r.observationId)).size!==rs.length||
       rs.some(r=>r.side!==rs[0].side||![-1,1].includes(r.side)||
         typeof r.observationId!=='string'||!r.observationId)){clear();return null;}
    if(rows.length&&rows.at(-1).rs[0].side!==rs[0].side) clear();
    if(rows.some(q=>q.rs.some(a=>rs.some(b=>a.observationId===b.observationId)))){clear();return null;}
    rows.push({t:f.t,readyAt:f.readyAt,rs});
    while(rows[0].t<f.t-2.4)rows.shift();
    if(recoverGaps&&previous&&f.flightBridge){
      const g=f.flightBridge;
      const anchors=rows.filter(q=>q.t<=g.from).slice(-4).concat(rows.slice(-4));
      const ids=anchors.flatMap(q=>q.rs.map(r=>r.observationId));
      if(g.readyAt===f.readyAt&&g.from>previous.t&&g.to===rows.at(-4)?.t&&
         g.side===previous.side&&ids.length===16&&ids.every((id,i)=>id===g.observationIds[i]))bridge=g;
    }
    // At higher frame rates subsample the *fit* only. The whole intervening
    // arc is checked against every available observation by joinBounces.
    const window=rows.filter(p=>f.t-p.t<=.22+1e-8);
    if(window.length<9||f.t-scanTime<.015||window.some(p=>p.rs.some(r=>r.direction[2]>=0)))return null;
    const w=window.length<=17?window:Array.from({length:17},(_,i)=>window[Math.round(i*(window.length-1)/16)]);
    if(f.t-lastHit<.18-1e-8)return null;
    const pivot=w.find((p,i)=>i>=3&&i<=w.length-4&&f.t-p.t>=.059&&f.t-p.t<=.16&&valley(w,i))?.t;
    if(pivot===undefined)return null;
    const stereo=w.filter(p=>p.rs.length===2);
    if(stereo.length<4||new Set(w.flatMap(p=>p.rs.map(r=>r.observationId))).size!==w.length+stereo.length)return null;
    scanTime=f.t;
    counts.scans++;
    let b=fitBounce(w,{pivot})??fitBounce(w.slice(1),{pivot});
    // Coarse bearings can leave inbound speed poorly constrained. Extend
    // only the incoming part of a *second* impact, keeping an independent
    // holdout and requiring the full intervening arc to agree.
    if(!b&&previous&&pivot-previous.t>.34){
      const longer=rows.filter(q=>f.t-q.t<=.31+1e-8&&q.t>previous.t+.025);
      if(longer.length>w.length&&longer.length<=30&&longer.every(q=>q.rs.every(r=>r.direction[2]<0))){
        const extended=fitBounce(longer,{pivot});
        if(extended&&joinBounces(previous,extended,rows,bridge))b=extended;
      }
    }
    if(!b||f.t-b.t>.18||b.t-lastHit<.18||
       stereo.filter(p=>p.t<b.t).length<2||stereo.filter(p=>p.t>b.t).length<2)return null;
    lastHit=b.t;
    counts.bounces++;
    const pair=joinBounces(previous,b,rows,bridge);
    bridge=null;
    previous=b;
    if(!pair)return null;
    previous=null;
    counts.doubleBounce++;
    return {...pair,method:'measured_floor_arc'};
  }
  return {push,report:()=>({counts:{...counts},confirmedPoints:0,scoreEligible:false})};
}
module.exports={createMeasuredFloor};
