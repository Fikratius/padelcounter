'use strict';
const assert=require('node:assert/strict'),api=require('../../engine/vision/event-history');
function runTests({reconstruct,collect,groups},check){
 const E=(kind,t,xyz,side,source='primary_geometry',readyAt=t+.02)=>({kind,t,xyz,side,source,readyAt});
 // A complete conditional history, with disputed first bounce.
 const cross=E('cross_net',.10,[5,10,1.3],1),floor=E('ground',.22,[5,15,.0325],1,'track_contact'),wall=E('wall',.32,[5,19.9675,.6],1,'glass_fit'),second=E('ground',.44,[5,17,.0325],1,'primary_geometry');
 const rival=E('racket',.225,[5,15,.35],1,'imm'),late=E('ground',.22,[5,15,.0325],1,'retro_pixels',.58);
 const ev=[cross,floor,wall,second,rival,late],options={lastHitter:-1,beam:32};
 const early=reconstruct(ev,{...options,asOf:.50}),after=reconstruct(ev,{...options,asOf:.60});
 check(early.hypotheses.some(h=>h.terminal?.winnerSide===-1)&&early.hypotheses.some(h=>h.terminal?.winnerSide===1),'opposite outcomes retained');
 check(after.hypotheses[0].terminal?.reason==='second_bounce'&&after.hypotheses[0].terminal.winnerSide===-1,'retrospective supports legal bounce first');
 check(after.hypotheses[0].events.some(e=>e.sources.includes('retro_pixels')),'late evidence attached');
 check(early.hypotheses.every(h=>h.events.every(e=>!e.sources.includes('retro_pixels'))),'no future evidence');
 check(JSON.stringify(early)===JSON.stringify(reconstruct(ev.filter(e=>e.readyAt<=.50),{...options,asOf:.50})),'prefix invariance');
 check(after.winnerSide===null&&after.hypotheses.every(h=>!h.confirmed&&!h.scoreEligible&&(!h.terminal||!h.terminal.scoreEligible)),'no scoring');
 const repeats=Array.from({length:30},()=>({...floor,source:'imm'}));
 const duplicate=reconstruct([...ev,...repeats],{...options,asOf:.60});
 check(JSON.stringify(duplicate.hypotheses.map(h=>[h.rank,h.terminal,h.events.map(e=>e.kind)]))===JSON.stringify(reconstruct([...ev,repeats[0]],{...options,asOf:.60}).hypotheses.map(h=>[h.rank,h.terminal,h.events.map(e=>e.kind)])),'correlated duplicate not multiplied');
 const old=reconstruct([E('ground',.20,[5,15,.0325],1,'retro_pixels',.9)],{...options,asOf:1});
 check(old.lateExcluded===1&&old.hypotheses.every(h=>!h.events.length),'bounded retrospective');
 const net=reconstruct([E('net_ball',.2,[5,10,.65],0,'imm')],options);
 check(net.hypotheses.every(h=>!h.terminal),'net alone not terminal');
 const ret=E('racket',.35,[5,17,1],1,'independent_racket'),crossBack=E('cross_net',.45,[5,10,1.3],-1),bounceBack=E('ground',.55,[5,5,.0325],-1),again=E('ground',.67,[5,3,.0325],-1);
 const multi=reconstruct([cross,floor,wall,ret,crossBack,bounceBack,again],options);
 check(multi.hypotheses.some(h=>h.terminal?.reason==='second_bounce'&&h.terminal.winnerSide===1&&h.events.some(e=>e.kind==='racket')),'return resets bounce count');
 const fence=reconstruct([cross,E('boundary',.2,[5,19.9675,.6],1,'track_contact')],options);
 check(fence.hypotheses.some(h=>h.events.some(e=>e.kind==='fence'))&&fence.hypotheses.some(h=>h.events.some(e=>e.kind==='wall')),'wall fence alternatives');
 const empty=reconstruct([],options);check(empty.status==='live_hypothesis'&&empty.winnerSide===null,'empty no winner');
 const capped=reconstruct(ev,{...options,maxGroups:1});check(capped.status==='budget_exceeded'&&capped.winnerSide===null,'budget fail closed');
 const unknown=reconstruct([],{});check(unknown.hypotheses.length===2,'unknown initial hitter retained');
 // Actual triangulated ray adapter on opposite halves around the net.
 const origins=s=>[[-s*.045,-.06,.76],[-s*.045,.06,.76]];
 const frames=[[-.5,.1],[.5,.15]].map(([x,t])=>({t,readyAt:t,rayEvidence:origins(Math.sign(x)).map((origin,i)=>({camera:Math.sign(x)+':'+i,origin,direction:[x-origin[0],-origin[1],1.4-origin[2]],angularSigma:.0001,side:Math.sign(x),provenance:'input_ray',readyAt:t}))}));
 const candidates=collect({rows:frames});check(candidates.some(e=>e.kind==='cross_net'&&e.side===1),'real ray geometry crossing adapter');
 const raw=collect({rows:frames.map(f=>({...f,rayEvidence:f.rayEvidence.map(r=>({...r,provenance:'temporal_pixel_supported'}))}))});check(!raw.some(e=>e.kind==='cross_net'),'weak rays cannot create primary crossing');
 const summarize=r=>({status:r.status,leadingOutcome:r.leadingOutcome,plausibleOutcomes:r.plausibleOutcomes,hypotheses:r.hypotheses.length,leading:r.hypotheses[0]?.events.map(e=>e.kind),leadingTerminal:r.hypotheses[0]?.terminal,groups:r.groups});
 return {early:summarize(early),after:summarize(after),multipleReturns:summarize(multi),net:summarize(net),boundary:summarize(fence),crossing:candidates};
}
const report=runTests(api,(x,msg)=>assert(x,msg));
const {runMultimodal}=require('../../engine/integration/multimodal');const a=runMultimodal(),b=runMultimodal({eventHistory:true});assert.deepEqual(a.trajectory,b.trajectory);assert.deepEqual(a.contacts,b.contacts);assert.equal(b.eventHistory.winnerSide,null);assert.equal(b.eventHistory.scoreEligible,false);console.log('EVENT_HISTORY '+JSON.stringify(report));

function integratedTests({reconstruct,fixture,runMultimodal,o,profile,cameraModel},check){
 const E=(kind,t,xyz,side,source,readyAt)=>({kind,t,xyz,side,source,readyAt});
 const cross=E('cross_net',.1,[5,10,1.3],1,'primary_geometry',.12);
 const wall=E('wall',.22,[5,19.9675,.15],1,'glass_fit',.24);
 const floor=E('ground',.22,[5,19.7,.0325],1,'imm',.24);
 const late=E('ground',.22,[5,19.7,.0325],1,'retro_pixels',.45);
 const opts={lastHitter:-1,beam:32};
 const early=reconstruct([cross,wall,floor,late],{...opts,asOf:.3}),after=reconstruct([cross,wall,floor,late],{...opts,asOf:.5});
 check(early.hypotheses[0].terminal?.reason==='direct_opponent_wall','early direct wall leads');
 check(!after.hypotheses[0].terminal&&after.hypotheses[0].events.some(e=>e.kind==='ground'&&e.sources.includes('retro_pixels')),'late floor changes leading history');
 check(after.winnerSide===null&&early.winnerSide===null,'no automatic score revision');
 const rows=[];
 for(const kind of ['floor','glass','flight']){
  const x=fixture({kind,gap:.20},{o,profile,cameraModel});
  const result=runMultimodal({...x,retrospective:true,eventHistory:{lastHitter:-1,asOf:x.frames.at(-1).t}});
  const r=result.eventHistory;
  check(r.winnerSide===null&&!r.scoreEligible&&!r.coverageComplete,'score isolated');
  if(kind==='floor')check(r.hypotheses.some(h=>h.events.some(e=>e.kind==='ground'&&e.sources.includes('retro_pixels'))),'retrospective floor reaches history');
  if(kind==='flight')check(!r.hypotheses.some(h=>h.terminal),'flight does not create terminal');
  rows.push({kind,recovered:result.retrospective.stats.recovered,retroContacts:result.retrospective.contacts.length,groups:r.groups,hypotheses:r.hypotheses.length,leading:r.hypotheses[0]?.events.map(e=>({kind:e.kind,sources:e.sources,t:e.t})),leadingOutcome:r.leadingOutcome,status:r.status});
 }
 return {lateChange:{before:early.hypotheses[0].terminal?.reason??'live',after:after.hypotheses[0].terminal?.reason??'live',beforeRank:early.hypotheses[0].rank,afterRank:after.hypotheses[0].rank},rows};
}

const {fixture}=require('./test_retrospective_pixels'),o=require('../../engine/vision/observability'),profile=require('./original-profile.json'),{cameraModel}=require('../../engine/vision/feedback-pixels');
const integrated=integratedTests({reconstruct:api.reconstruct,fixture,runMultimodal,o,profile,cameraModel},(x,msg)=>assert(x,msg));console.log('EVENT_HISTORY_INTEGRATED '+JSON.stringify(integrated));
