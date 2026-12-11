// A single ray constrains direction, not depth. Preserve it for later
// evidence fusion, without promoting it to an observed 3D position.
function opticalRayEvidence(rays){
 return rays.map(r=>({camera:r.camera,side:r.side,origin:r.origin.slice(),direction:r.direction.slice(),angularSigma:r.angularSigma}));
}
function trackOpticalFrames(frames,cameras,{triangulate,createTracker,ray,angularSigma=.0005}){
 const xyz=v=>[v.x,v.y,v.z], by=new Map(cameras.map(c=>[c.id,c])),tracker=createTracker(),out=[];
 for(const f of frames){
  const rays=f.observations.filter(o=>o.occlusion!=='unknown'&&by.has(o.id)&&Number.isFinite(o.u)&&Number.isFinite(o.v)&&o.u>=0&&o.u<=1280&&o.v>=0&&o.v<=800).map(o=>{const c=by.get(o.id);return {camera:c.id,side:c.s,origin:xyz(c.position),direction:xyz(ray(c,o)),angularSigma}});
  const candidates=[];
  for(let i=0;i<rays.length;i++)for(let j=i+1;j<rays.length;j++){if(rays[i].side!==rays[j].side)continue;const p=triangulate([rays[i],rays[j]]);if(p&&Math.sign(p.position[0])===rays[i].side)candidates.push(p)}
  const step=tracker.step(f.t,candidates);
  out.push({...step,observations:rays.map(r=>r.camera),candidateCount:candidates.length,rayEvidence:opticalRayEvidence(rays),evidenceMode:step.observed?'stereo':rays.length===1?'mono':rays.length>1?'unresolved-multi':'none'});
 }
 return out;
}

function makeOpticalReplay({frames,cameras,optics,core,initial=null,contextSamples=[]}){
 const tracked=trackOpticalFrames(frames,cameras,{...core,ray:optics.ray}),legacy=optics.judge(frames,cameras),stereo=optics.stereo(frames,cameras);
 const events=[],annotations=[];
 // Contextual attempts are advisory; never manufacture a confirmed serve.
 const detector=typeof detectServeAttempts==='function'?detectServeAttempts:
   (typeof module!=='undefined'&&module.exports&&typeof require==='function'?require('../vision/serve-detector.js').detectServeAttempts:null);
 const contextual=detector?detector(contextSamples):[];
 annotations.push(...contextual.map(e=>({...e,readyAt:e.readyAt??e.t})));
 const add=(event,readyAt)=>events.push({event:{...event,id:"opt-"+(events.length+1),confirmed:true},readyAt});
 // Player identity and service order are supplied only in the labelled synthetic lab.
 // Real clips contain no verified initial match state or persistent identities.
 const m=initial?core.createMatchEngine(initial):null;
 if(m){
  for(const s of legacy.serveLog??[]){
   const state=m.snapshot(),side=state.serverTeam===state.nearTeam?-1:1,court=s.lane===-s.side?"right":"left";
   if(state.phase!=="await_serve")break;
   const near=stereo.filter(r=>r.t>=s.prep&&r.t<=s.prep+.43);
   const p=near[0]?.p,hit=p&&near.filter(r=>r.t<s.prep+.35&&Math.hypot(r.p.x-p.x,r.p.y-p.y)<.24&&r.p.z>.27&&r.p.z<1.04).at(-1);
   const leave=hit&&near.find(r=>r.t>hit.t&&r.t-hit.t<.15&&-s.side*(r.p.x-hit.p.x)>.28&&-s.side*(r.p.x-hit.p.x)/(r.t-hit.t)>4.4);
   if(!leave||s.side!==side||court!==state.serviceCourt){add({kind:"unresolved_end",t:s.readyAt},s.readyAt);m.consume(events.at(-1).event);break;}
   const ballId="synthetic-attempt-"+events.length;
   add({kind:"serve",t:leave.t,playerId:state.server,court,ballId},s.readyAt);m.consume(events.at(-1).event);
   const kind={valid:"serve_legal",fault:"serve_fault",let:"serve_let"}[s.kind]??"unresolved_end";
   add({kind,t:s.readyAt,ballId},s.readyAt);m.consume(events.at(-1).event);
  }
  const d=legacy.decision,state=m.snapshot();
  if(d&&state.phase==="rally"&&d.readyAt>=state.serveAt){
   add({kind:"terminal",t:d.readyAt,winnerSide:d.winnerSide,ballId:state.ballId,reason:d.kind??"legacy-optical",proof:[d.reason??"legacy referee"]},d.readyAt);m.consume(events.at(-1).event);
  }
 }
 for(const s of legacy.serveLog??[])annotations.push({t:s.prep,readyAt:s.readyAt,kind:"serve",side:s.side,detail:s.kind,attempt:s.attempt});
 for(const e of legacy.events??[])annotations.push({t:e.t,readyAt:e.confirmedAt,kind:e.type,side:e.side});
 if(legacy.decision)annotations.push({t:legacy.decision.t,readyAt:legacy.decision.readyAt,kind:"optical-terminal",side:legacy.decision.winnerSide,detail:legacy.decision.reason});
 annotations.sort((a,b)=>a.readyAt-b.readyAt);
 return {tracked,events,annotations,legacy,stereo,initial,contextual};
}

function opticalStateAt(replay,t,{createMatchEngine,rallyPhase}){
 const confirmed=replay.annotations.filter(e=>e.readyAt<=t),visible=replay.tracked.filter(e=>e.t<=t),current=visible.at(-1)??null;
 const m=replay.initial?createMatchEngine(replay.initial):null;
 if(m)for(const e of replay.events)if(e.readyAt<=t)m.consume(e.event);
 const d=replay.legacy.decision,localDecision=d&&d.readyAt<=t?d:null;
 const localServe=confirmed.filter(e=>e.kind==="serve").at(-1)??null;
 const phase=localDecision?"local_end":localServe?(localServe.detail==="valid"?"rally":localServe.detail==="blank"?"unknown":"serve_review"):rallyPhase(replay.stereo,t)?"rally_observed":"unknown";
 return {state:m?.snapshot()??null,journal:m?.journal()??[],localDecision,localServe,phase,current,confirmed,observedCount:visible.filter(e=>e.observed).length,packets:visible.length};
}
function semanticControl(initial){
 const events=[],annotations=[],tracked=[];
 function add(kind,t,extra={}){
  events.push({readyAt:t,event:{id:"control-"+events.length,confirmed:true,t,kind,...extra}});
  annotations.push({t,readyAt:t,kind,side:extra.winnerSide??extra.fromSide??null,detail:"синтетическое событие, не оптический детектор"});
 }
 add("serve",1,{playerId:"A1",court:"right",ballId:"c1"});
 add("serve_fault",2,{ballId:"c1"});
 add("serve",4,{playerId:"A1",court:"right",ballId:"c2"});
 add("serve_let",5,{ballId:"c2"});
 add("serve",7,{playerId:"A1",court:"right",ballId:"c3"});
 add("serve_legal",8,{ballId:"c3"});
 add("terminal",11,{ballId:"c3",winnerSide:-1,reason:"control",proof:["synthetic"]});
 add("serve",16,{playerId:"A1",court:"left",ballId:"c4"});
 add("serve_legal",17,{ballId:"c4"});
 add("legal_return",18,{ballId:"c4",fromSide:1});
 add("terminal",20,{ballId:"c4",winnerSide:1,reason:"control",proof:["synthetic"]});
 return {initial,events,annotations,tracked,legacy:{decision:null},stereo:[]};
}
if(typeof module!=='undefined'&&module.exports)module.exports={trackOpticalFrames,makeOpticalReplay,opticalStateAt,semanticControl};
