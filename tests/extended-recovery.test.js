'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const {createOpticalSession}=require('../engine/integration/optical-session');
const {pixels}=require('../engine/vision/optical-fixture');
const {camerasForMount}=require('../engine/vision/observability');

function replay({mountSide=1,across=true,mono=true,gap=.4,z=2.1,shift=0,
                 extendedRecovery=true,interfere=false,delay=.2}={}){
 const rig=camerasForMount(mountSide);
 const session=createOpticalSession({schema:'swoosh-rays-v1',clockId:'simulation',
   fps:50,matchId:'hidden-flight',start:0,mountSide,firstServerSide:-1},{extendedRecovery});
 const actual=t=>{
  const d=t-.7;
  return [5+.5*d+(d>0?shift:0),across?10+10*d:14+4*d,z-4.905*d*d];
 };
 const links=[],available=new Set(),hidden=[];
 for(let i=0;i<=70;i++){
  const t=i/50,missing=Math.abs(t-.7)<gap/2-1e-8;
  const rays=pixels(rig,actual(t),t,i,.125);
  let candidates=missing?[]:rays;
  if(mono&&candidates.length>1)candidates=[rays[i%2]];
  if(missing)hidden.push(t);
  if(interfere&&i===35){
   candidates=[...pixels(rig,[5,6,1.4],t,i,0),...pixels(rig,[5,14,1.4],t,i,0)];
  }
  for(const r of candidates)available.add(r.observationId);
  const x=session.push({t,readyAt:t+delay,candidates});
  const link=x.ballTrack.occlusion??x.ballTrack.handoff;
  if(!link)continue;
  assert.equal(link.readyAt,x.readyAt);
  assert.ok(link.observationIds.every(id=>available.has(id)));
  assert.equal(link.scoreEligible,false);
  assert.equal(link.identityCertified,false);
  links.push(link);
 }
 const out=session.finish();
 assert.equal(out.points.length,0);
 assert.equal(out.exchanges,0);
 return {links,hidden,actual,stats:out.tracking.recovery};
}
for(const mountSide of [-1,1])for(const [across,gap] of [[true,.4],[true,.64],[false,.32]]){
 const options={mountSide,across,gap,mono:across};
 test('restores held-out flight ticks, mount '+mountSide+' crossing '+across+' gap '+gap,()=>{
  const {links,hidden,actual,stats}=replay(options);
  assert.equal(links.length,1,JSON.stringify(stats));
  const [link]=links;
  assert.deepEqual(link.positions.map(p=>p.t),hidden);
  assert.ok(link.readyAt>=link.to+.08+.2-1e-8);
  assert.equal(link.status,across?'conditional_clear_crossing':'conditional_same_side_flight');
  for(const p of link.positions){
   assert.equal(p.observed,false);
   assert.equal(p.readyAt,link.readyAt);
   assert.ok(Math.hypot(...p.xyz.map((x,j)=>x-actual(p.t)[j]))<.10);
  }
  assert.equal(replay({...options,extendedRecovery:false}).links.length,0);
 });
}
for(const bad of [{gap:.84},{gap:.56,across:false,mono:false},{shift:1.8},{z:.94},
 {interfere:true},{across:false,mono:true},{across:false,mono:false,shift:1.5}]){
 test('rejects '+JSON.stringify(bad),()=>assert.equal(replay(bad).links.length,0));
}
test('stereo handoff fills empty ticks once without duplicating delayed crossing',()=>{
 const {links,hidden,actual}=replay({mono:false,gap:.4,delay:.05});
 assert.equal(links.length,1);
 assert.equal(links[0].source,'net_blind_zone_bridge');
 assert.deepEqual(links[0].positions.map(p=>p.t),hidden);
 for(const p of links[0].positions)
  assert.ok(Math.hypot(...p.xyz.map((x,j)=>x-actual(p.t)[j]))<.10);
});
test('delayed support extends the matching live exchange only',()=>{
 const {createAutomaticScoreFlow}=require('../engine/integration/automatic-score-flow');
 for(const attemptId of ['open','wrong']){
  const flow=createAutomaticScoreFlow();
  const base={t:0,readyAt:.02,attemptId:'open'};
  flow.push({t:0,readyAt:.02,candidates:[]},[
   {...base,kind:'rally_start_candidate',id:'start',reason:'opposing_inward_flights'},
   {...base,kind:'exchange_candidate',id:'exchange',departures:[{side:-1},{side:1}]}
  ]);
  flow.push({t:.94,readyAt:.96,candidates:[]},[{
   kind:'net_crossing_candidate',t:.52,readyAt:.96,from:.2,to:.84,attemptId,
   observationIds:Array.from({length:10},(_,i)=>'ray'+i),confirmed:false,scoreEligible:false
  }]);
  const decision=flow.push({t:3.2,readyAt:3.22,candidates:[]});
  assert.equal(decision?.kind,attemptId==='open'?undefined:'review');
 }
});
test('release links to the serve preceding the gap and never crosses a new serve',()=>{
 const {createRallySegmentation}=require('../engine/integration/rally-segmentation');
 const rig=camerasForMount(1);
 const {recoverArc}=require('../engine/vision/ray-handoff');
 const sample=i=>{
  const t=i/50,d=t-.7,rs=pixels(rig,[5+.5*d,10+10*d,2.1-4.905*d*d],t,i,.125);
  return {t,rs:[rs[i%2]]};
 };
 const pre=Array.from({length:11},(_,i)=>sample(i+9));
 const post=Array.from({length:5},(_,i)=>sample(i+51));
 const ticks=Array.from({length:31},(_,i)=>(i+20)/50);
 const handoff=recoverArc(pre,post,ticks,1.12);
 assert.equal(handoff.status,'conditional_clear_crossing');
 for(const newServe of [false,true]){
  const seg=createRallySegmentation();
  const cue=t=>({t,readyAt:t+.02,source:'serve_windows',kind:'serve_departure_candidate',
   side:-1,observationIds:['serve'+t]});
  const [serve]=seg.push({t:.2,readyAt:.22,candidates:[],serveCue:cue(.2)});
  assert.equal(serve.kind,'serve_attempt_candidate');
  const next=seg.push({t:.8,readyAt:.8+.02,candidates:[],serveCue:newServe?cue(.8):null});
  assert.equal(next.some(e=>e.kind==='serve_attempt_candidate'),newServe);
  const events=seg.push({t:1.1,readyAt:1.12,candidates:post.at(-1).rs,handoff});
  const jump=events.find(p=>p.kind==='net_crossing_candidate');
  if(newServe)assert.equal(jump,undefined);
  else assert.equal(jump.attemptId,serve.id);
 }
});
