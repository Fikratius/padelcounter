'use strict';
const assert=require('node:assert/strict'),{optimize}=require('../../engine/vision/rally-global'),{reconstruct}=require('../../engine/vision/event-history'),o=require('../../engine/vision/observability');
function experiments({optimize,reconstruct,o},check){
 const cameras=o.cameras.map(c=>({id:c.id,s:c.side,position:c.o,forward:c.f,right:c.r})),calibration=o.profile;
 const E=(kind,t,xyz,side,source='primary_geometry',readyAt=t+.02)=>({kind,t,xyz,side,source,readyAt});
 function fixture({multi=false,mono=false,noise=0,context=false,fps=60}={}){
  const t0=.2,t1=.48,rows=[],truth=new Map(),rand=(i,j)=>Math.sin((i+1)*12.9898+j*78.233)*.8;
  function p(t){const d=t-t0,z=.0325+(d<0?-3:2.7)*d-4.905*d*d,k=multi?Math.max(0,t-t1):0;return [5+.2*t,14+2*t-8*k,z+2.5*k];}
  const end=multi?.80:.55;
  for(let i=0;i<=Math.floor(end*fps);i++){const t=i/fps,xyz=p(t),raw=[];truth.set(t,xyz);
   for(const c of o.cameras.filter(c=>c.side===1)){if(mono&&t>.08&&t<.30&&c.id==='1:1')continue;const q=o.project(c,xyz);if(!q.inFrame||q.tape)continue;const v=q.vec.slice();v[1]+=noise*rand(i,1+(c.id==='1:1'?3:0));v[2]+=noise*rand(i,2);raw.push({camera:c.id,side:c.side,origin:c.o,direction:v,angularSigma:Math.max(.0005,noise/Math.hypot(...v)),provenance:'input_ray',readyAt:t});}
   rows.push({t,readyAt:t,rayEvidence:raw});
  }
  const floor=E('ground',t0,p(t0),1,'imm'),racket=E('racket',t1,p(t1),1,'independent_racket'),rival=E('racket',t0,p(t0),1,'glass_fit');
  const ev=[floor,rival,...(multi?[racket]:[])];
  const rackets=multi?[{t:t1,readyAt:t1+.01,xyz:p(t1),side:1,observed:true,sigma:.05,playerId:'B'}]:[];
  const players=multi?[{t:t1,readyAt:t1+.01,xyz:[p(t1)[0],p(t1)[1],0],side:1,observed:true,sigma:.1,playerId:'B'}]:[];
  if(context)for(const [playerId,dx] of [['B',1.8],['C',-1.8]]){
   rackets.push({t:t0,readyAt:.40,xyz:[p(t0)[0]+dx,p(t0)[1],.8],side:1,observed:true,sigma:.05,playerId,sideCoverageComplete:true});
   players.push({t:t0,readyAt:.40,xyz:[p(t0)[0]+Math.sign(dx)*2,p(t0)[1],0],side:1,observed:true,sigma:.1,playerId,sideCoverageComplete:true});
  }
  return {rows,truth,ev,cameras,calibration,racketContext:rackets,playerContext:players};
 }
 function run(x,asOf=Infinity,extra={},options={}){const history=reconstruct(x.ev,{lastHitter:-1,asOf,beam:32});return optimize({...x,history,...extra},{asOf,...options});}
 const x=fixture(),a=run(x,.18),b=run(x),m=fixture({multi:true,mono:true,noise:.001,context:true}),c=run(m),early=run(m,.27);
 check(a.hypotheses[0].events.length===0,'flight before contact');
 check(b.hypotheses.every(h=>h.events.length>0),'full data reject free flight');
 check(early.hypotheses[0].events[0].kind==='racket'&&early.status==='ambiguous','early alternatives retained');
 check(c.hypotheses[0].events.map(e=>e.kind).join('/')==='ground/racket','late data changes earlier contact');
 check(c.hypotheses[0].contextSamples>=2,'observed player and racket context used');
 const without=run(m,Infinity,{racketContext:m.racketContext.filter(q=>q.t!==.2),playerContext:m.playerContext.filter(q=>q.t!==.2)});
 check(without.status==='ambiguous'&&without.plausibleOutcomes.length>1,'missing context does not imply absence');
 const incomplete=run(m,Infinity,{racketContext:m.racketContext.filter(q=>q.playerId!=='C'),playerContext:m.playerContext.filter(q=>q.playerId!=='C')});
 check(incomplete.status==='ambiguous','one far player cannot exclude other racket');
 const prefix={...m,rows:m.rows.filter(f=>f.t<=.27),racketContext:m.racketContext.filter(q=>q.readyAt<=.27),playerContext:m.playerContext.filter(q=>q.readyAt<=.27)};
 check(JSON.stringify(early)===JSON.stringify(run(prefix,.27)),'availability prefix invariant');
 const dup={...x,rows:x.rows.map(f=>({...f,rayEvidence:[...f.rayEvidence,...f.rayEvidence]}))};check(JSON.stringify(run(dup))===JSON.stringify(b),'duplicate rays do not inflate evidence');
 check(run({...x,rows:x.rows.map(f=>({...f,rayEvidence:[]}))}).status==='insufficient_support','empty data');
 check(run(x,Infinity,{calibration:{...calibration,width:640}}).status==='geometry_mismatch','reject changed geometry');
 check(run(x,Infinity,{}, {maxSamples:16}).status==='budget_exceeded','budget fail closed');
 const s=r=>({status:r.status,samples:r.samples,candidates:r.candidates,accepted:r.accepted,leading:r.hypotheses?.[0]?.events.map(e=>({kind:e.kind,t:e.t})),cost:r.hypotheses?.[0]?.cost,components:r.hypotheses?.[0]?.components,contextSamples:r.hypotheses?.[0]?.contextSamples,conditionalWinner:r.leadingOutcome,plausibleOutcomes:r.plausibleOutcomes,other:r.hypotheses?.slice(0,4).map(h=>({events:h.events.map(e=>e.kind),cost:h.cost}))});
 const err=(r,t)=>{const p=r.hypotheses?.[0]?.trajectory.find(q=>Math.abs(q.t-t)<1e-8)?.xyz,q=m.truth.get(t);return p&&q?Math.hypot(...p.map((v,i)=>v-q[i])):null;};
 for(const r of [a,b,c,early,without,incomplete])check(r.winnerSide===null&&!r.scoreEligible&&r.hypotheses.every(h=>!h.confirmed&&h.trajectory.every(p=>!p.observed&&!p.scoreEligible)),'no scoring/measurement fabrication');
 return {beforeImpact:s(a),afterImpact:s(b),earlyAmbiguous:s(early),lateJoint:s(c),withoutContext:s(without),incompleteContext:s(incomplete),errors:[.1,.15,.2,.25].map(t=>({t,early:err(early,t),late:err(c,t)}))};
}
const report=experiments({optimize,reconstruct,o},(x,msg)=>assert(x,msg));console.log('RALLY_GLOBAL '+JSON.stringify(report));
