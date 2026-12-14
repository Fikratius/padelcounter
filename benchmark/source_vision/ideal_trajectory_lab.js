'use strict';
// Independent synthetic trajectory generator. Exact positions are used only
// to simulate optics and grade output; not supplied to the camera tracker.
const fs=require('node:fs');
const {optics,projectFrame}=require('./optical_recovery_full');
const {uniqueStereo}=require('../../engine/vision/ray-flight');
const {createContinuousMHT}=require('../../engine/vision/neural-physical-mht');
const {contactCandidates}=require('../../engine/vision/contact-candidates');
const {judgeRally}=require('../../engine/rally/fip-rally');
const R=.0325,G=9.81,dist=(a,b)=>Math.hypot(...a.map((x,j)=>x-b[j]));
function fixture(name,offset=0){
 const start=[3+offset,2.4,.85],landing=[7-offset,14,R],hit=[7.8-offset,17,1.05];
 const common=[{t:0,p:start,kind:'serve',side:-1},{t:.84,p:landing,kind:'ground',side:1},{t:1.24,p:hit,kind:'racket',side:1}];
 const end={
  net:[{t:1.76,p:[5+offset,10+R,.55],kind:'net',side:1},{t:2.00,p:[5.1+offset,10.6,R],kind:'ground',side:1}],
  wall:[{t:2.14,p:[3+offset,R,1.2],kind:'wall',side:-1}],
  double:[{t:2.14,p:[3+offset,3,R],kind:'ground',side:-1},{t:2.70,p:[2.3+offset,1.1,R],kind:'ground',side:-1}],
  contra:[{t:1.48,p:[8.4-offset,20-R,1.1],kind:'wall',side:1},{t:2.10,p:[6+offset,12,R],kind:'ground',side:1}]
 }[name];
 const knots=[...common,...end],last=knots.at(-1),d=.16;
 const v=last.kind==='wall'?[1,8,-.4]:[.5,last.side*.4,2.4];
 const tail={t:last.t+d,p:last.p.map((x,j)=>x+d*v[j]-(j===2?G*d*d/2:0)),kind:'tail',side:last.side};
 const all=[...knots,tail];
 function xyz(t){
  const i=Math.min(all.length-2,Math.max(0,all.findIndex(q=>q.t>=t-1e-9)-1));
  const a=all[i],b=all[i+1],d=b.t-a.t,u=Math.max(0,Math.min(d,t-a.t));
  return a.p.map((x,j)=>x+(b.p[j]-x)*u/d+(j===2?G*u*(d-u)/2:0));
 }
 function people(t){
  // Synthetic stationary players with server and receiver near contacts.
  // This is a fixed occlusion stress case, not a human movement simulator.
  return {t,valid:true,players:[{xy:[start[0]-.55,2.6],side:-1},{xy:[7.6,6.8],side:-1},{xy:[Math.min(9.7,hit[0]+.55),17.1],side:1},{xy:[2.4,13.3],side:1}]};
 }
 return {name,offset,knots,xyz,people,duration:tail.t,winner:name==='double'?1:-1};
}
function maxGap(rows,dt){let longest=0,n=0;for(const q of rows){n=q?0:n+1;longest=Math.max(longest,n);}return +(longest*dt).toFixed(3);}
function gradeContacts(points,truth){
 const events=contactCandidates(points,{maxGap:.12,racketSigmaMultiplier:0});
 const kind={ground:'ground_candidate',net:'net_candidate',wall:'wall_or_fence_candidate',racket:'possible_racket_candidate'};
 const rows=truth.filter(q=>kind[q.kind]).map(q=>({kind:q.kind,t:q.t,found:events.some(e=>e.kind===kind[q.kind]&&Math.abs(e.t-q.t)<=.075&&dist(e.xyz,q.p)<=.5)}));
 const falseCandidates=events.filter(e=>!truth.some(q=>kind[q.kind]===e.kind&&Math.abs(e.t-q.t)<=.075&&dist(e.xyz,q.p)<=.5)).length;
 return {rows,found:rows.filter(q=>q.found).length,total:rows.length,falseCandidates,events};
}
function ruleControl(f){
 const es=f.knots.slice(2).map(q=>({kind:q.kind==='net'?'net_ball':q.kind,t:q.t,side:q.side,legalContact:true,ballId:'synthetic',confirmed:true}));
 return judgeRally({lastHitter:-1,ballId:'synthetic',coverageComplete:true,initialBounces:1,initialCrossed:true,events:es});
}
function gradePoints(points,truth,dt){
 const errors=points.map(p=>dist(p.xyz,truth(p.t))).sort((a,b)=>a-b);
 return {count:points.length,within25cm:errors.filter(x=>x<=.25).length,medianError:errors.length?errors[Math.floor(errors.length/2)]:null,p95Error:errors.length?errors[Math.min(errors.length-1,Math.floor(errors.length*.95))]:null};
}
function runCase(f,api,cs,fps){
 const frames=[],reason={},dt=1/fps;
 const n=Math.round(f.duration*fps);
 for(let i=0;i<=n;i++){
  const t=i/fps,p=f.xyz(t),q=projectFrame(api,cs,p,f.people(t),t);
  const empty=projectFrame(api,cs,p,{t,valid:false,players:[]},t);
  for(const [k,v] of Object.entries(q.reason))reason[k]=(reason[k]??0)+v;
  frames.push({t,p,geometric:q.ideal,clearQualified:empty.qualified,qualified:q.qualified});
 }
 const modes={};
 for(const k of ['geometric','clearQualified','qualified']){
  const tr=createContinuousMHT({neuralWeight:0,embeddingWeight:0,retainStereoSeeds:true,rapidSurfaceTransitions:true,courtTopology:true});
  const direct=[],selected=[],observed=[],stereo=[],tracked=[],monoDepth=[];
  let candidateCount=0,admitted=0;
  for(let i=0;i<frames.length;i++){
   const f0=frames[i],rs=f0[k],t=f0.t;
   const q=uniqueStereo(rs);
   observed.push(rs.length>0);stereo.push(!!q);
   if(q)direct.push({t,readyAt:t,xyz:q.xyz,sigma:q.sigma});
   const ids={'П1':'1:0','П2':'1:1','Л1':'-1:0','Л2':'-1:1'};
   const candidates=rs.map(r=>({...r,camera:ids[r.camera],observationId:i+'/'+ids[r.camera],readyAt:t}));
   const result=tr.push([{t,readyAt:t,candidates}]),a=result.rows[0];candidateCount+=candidates.length;admitted+=result.diagnostics.available;
   tracked.push(!!a.selected);
   if(a.selected){
    const p={t,readyAt:t,xyz:a.selected.xyz,sigma:a.selected.sigma};
    selected.push(p);if(rs.length===1)monoDepth.push(p);
   }
  }
  if(admitted!==candidateCount)throw Error('camera adapter rejected rays: '+admitted+'/'+candidateCount);
  modes[k]={candidateCount,admitted,any:observed.filter(Boolean).length,mono:frames.filter(f=>f[k].length===1).length,twoRays:frames.filter(f=>f[k].length===2).length,usableStereo:stereo.filter(Boolean).length,maxBlindSeconds:maxGap(observed,dt),maxStereoGapSeconds:maxGap(stereo,dt),maxMHTGapSeconds:maxGap(tracked,dt),direct:gradePoints(direct,f.xyz,dt),mht:gradePoints(selected,f.xyz,dt),monoMHT:gradePoints(monoDepth,f.xyz,dt),contactsDirect:gradeContacts(direct,f.knots),contactsMHT:gradeContacts(selected,f.knots)};
 }
 const oracle=frames.map(({t,p})=>({t,xyz:p,readyAt:t,sigma:0}));
 return {name:f.name,offset:f.offset,fps,frames:frames.length,truth:f.knots,winner:f.winner,ruleControl:ruleControl(f),oracleContacts:gradeContacts(oracle,f.knots),reason,modes};
}
function main(out){
 const api=optics(),cs=api.makeSwoosh14(.12,25);
 const results=[];
 for(const fps of [50,100])for(const offset of [0,-1.7,1.7])for(const name of ['net','wall','double','contra']){
  const r=runCase(fixture(name,offset),api,cs,fps);results.push(r);
  console.log(fps,offset,name,r.frames,r.modes.qualified.any,r.modes.qualified.usableStereo,r.modes.qualified.mht.count,r.modes.qualified.contactsMHT.found+'/'+r.modes.qualified.contactsMHT.total);
 }
 fs.writeFileSync(out,JSON.stringify({results,geometry:{baseline:.12,height:.76,yaw:25,width:api.W,heightPx:api.H},scoreEligible:false,limitations:['Synthetic deterministic gravity arcs, no air drag/spin or real pixel noise; exact center supplied only for rendering and grading.','Single fixed simplified occlusion layout per trajectory, no dynamic human masks or racket pixel detector.','Rule control receives truth events; camera-derived contact candidates remain unverified.','Geometric mode includes sub-threshold and partially visible balls, not actual detections.','Only synthetic trajectories, not an estimate of real match accuracy.']},null,2));
}
if(require.main===module)main(process.argv[2]);
module.exports={fixture,runCase,gradeContacts,ruleControl};
