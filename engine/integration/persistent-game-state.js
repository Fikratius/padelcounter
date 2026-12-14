'use strict';
// Research scoreboard hypotheses. Internal counterfactual events are NEVER
// emitted as verified sensor events or passed into the official timeline.
const {createMatchEngine}=require('../rally/match');
const finite=Number.isFinite,copy=x=>JSON.parse(JSON.stringify(x));
const canonical=x=>Array.isArray(x)?x.map(canonical):x&&typeof x==='object'?Object.fromEntries(Object.keys(x).sort().map(k=>[k,canonical(x[k])])):x;
const sig=x=>JSON.stringify(canonical(x));
const proof=e=>Array.isArray(e.proof)&&e.proof.length>0&&e.proof.every(p=>typeof p==='string'&&p.length>0);
const trusted=e=>e.confirmed===true&&e.source==='independent_verified_sensor'&&proof(e);
const outcomes=['live_even_returns','live_odd_returns','team_0_point','team_1_point'];
const known=new Set(['serve','serve_legal','serve_fault','serve_let','serve_point','legal_return','terminal','side_map']);
function replayPersistentGameState(events,config={}, {asOf=Infinity,maxHistories=64}={}){
 if(!Array.isArray(events)||!(finite(asOf)||asOf===Infinity)||!Number.isInteger(maxHistories)||maxHistories<4||maxHistories>256)throw Error('invalid history limits');
 const empty=(reason)=>({status:'review',reason,officialScore:null,confirmedPrefix:null,hypotheses:[],unknownResidual:true,scoreEligible:false,autonomousScoreCertified:false});
 if(config.rosterVerified!==true||config.startVerified!==true)return empty('unverified_match_start_or_roster');
 if(!Array.isArray(config.teamIds)||config.teamIds.length!==2||new Set(config.teamIds).size!==2||config.teamIds.some(x=>typeof x!=='string'||!x))throw Error('invalid team ids');
 const seen=new Map(),ordered=[];
 for(const e of events){
  if(!e||typeof e.id!=='string'||!e.id||e.id.startsWith('@counterfactual:')||typeof e.kind!=='string'||!finite(e.t)||e.t<0||!finite(e.readyAt)||e.readyAt<e.t)throw Error('invalid history event');
  const k=sig(e);if(seen.has(e.id)){if(seen.get(e.id)!==k)throw Error('conflicting event id');continue;}seen.set(e.id,k);
  if(e.readyAt<=asOf)ordered.push(copy(e));
 }
 ordered.sort((a,b)=>a.t-b.t||a.id.localeCompare(b.id));
 const gaps=new Map(ordered.filter(e=>e.kind==='observation_gap').map(e=>[e.id,e]));
 const constraints=new Map();
 for(const e of ordered.filter(e=>e.kind==='gap_constraint')){
  const g=gaps.get(e.gapId);
  if(!trusted(e)||!g||e.t<g.t||!Array.isArray(e.allowedOutcomes)||!e.allowedOutcomes.length||e.allowedOutcomes.some(x=>!outcomes.includes(x)))throw Error('invalid gap constraint');
  const prev=constraints.get(e.gapId)??outcomes;
  constraints.set(e.gapId,prev.filter(x=>e.allowedOutcomes.includes(x)));
 }
 const create=trace=>{const engine=createMatchEngine(config);for(const e of trace){if(engine.consume(e).phase==='review')throw Error('invalid internal replay');}return engine;};
 let branches=[{engine:create([]),trace:[],choices:[]}],prefix=branches[0].engine.snapshot(),uncertain=false,unknownResidual=false,reason=null,last=-Infinity;
 const audit=[];
 const mark=(why)=>{unknownResidual=true;reason??=why;};
 const extend=(b,e,choice)=>{const trace=b.trace.concat(e?[e]:[]),engine=create(trace);return {engine,trace,choices:b.choices.concat(choice)};};
 function synthetic(g,s,choice){
  const base={id:'@counterfactual:'+g.id+':'+choice,t:g.t,confirmed:true,ballId:s.ballId};
  if(choice==='live_even_returns')return null;
  if(choice==='live_odd_returns')return {...base,kind:'legal_return',fromSide:s.receivingSide};
  const team=choice==='team_0_point'?0:1;
  return {...base,kind:'terminal',winnerSide:team===s.nearTeam?-1:1,reason:'hypothetical_gap_outcome',proof:['counterfactual_only']};
 }
 for(const e of ordered){
  if(e.kind==='gap_constraint')continue; // availability filtered above; offline constraints may resolve earlier branches
  if(e.kind!=='observation_gap'&&e.confirmed!==true)continue;
  if(e.t<=last){mark('ambiguous_event_order');break;}
  if(e.kind==='observation_gap'){
   if(!finite(e.start)||e.start<0||e.start>=e.t||e.start<last){mark('invalid_gap_interval');break;}
   uncertain=true;
   // An unknown-length match interval may contain several points or missed
   // serves. Never imply that the four modeled outcomes exhaust that case.
   if(!(trusted(e)&&e.scope==='single_live_rally'&&e.maxMissedPoints===1))mark('unbounded_gap_scope');
   const allowed=constraints.get(e.id)??outcomes,next=[];
   for(const b of branches){
    const s=b.engine.snapshot();
    if(s.phase!=='rally'||!s.sideMapConfirmed){mark('unsupported_gap_phase');continue;}
    for(const outcome of allowed){
     const choice={gapId:e.id,start:e.start,end:e.t,outcome,prior:{ballId:s.ballId,pointId:s.pointId,nearTeam:s.nearTeam,receivingSide:s.receivingSide},confirmed:false};
     next.push(extend(b,synthetic(e,s,outcome),choice));
     if(next.length>maxHistories)break;
    }
    if(next.length>maxHistories)break;
   }
   if(next.length>maxHistories){mark('history_budget_exceeded');audit.push({id:e.id,kind:e.kind,status:'budget_exceeded',retainedAtPreviousEvent:branches.length});break;}
   branches=next;audit.push({id:e.id,kind:e.kind,remaining:branches.length,scopeCertified:trusted(e)&&e.scope==='single_live_rally'&&e.maxMissedPoints===1});
  }else{
   if(!trusted(e)||!known.has(e.kind)){mark('unsupported_or_unverified_event:'+e.id);break;}
   const next=[];let incompatible=0;
   for(const b of branches){
    const s=b.engine.snapshot();
    // A compatible serve without a verified side map is unresolved, not
    // evidence against that history. Retain an explicit unknown residual.
    if(e.kind==='serve'&&s.phase==='await_serve'&&!s.sideMapConfirmed&&e.playerId===s.server&&e.court===s.serviceCourt){mark('missing_side_map');continue;}
    if(s.phase==='finished'||e.kind==='side_map'&&s.phase!=='await_serve'){incompatible++;continue;}
    // Only the normalized, independently adjudicated engine-event contract
    // is accepted here; raw contact candidates cannot be used to eliminate.
    const normalized={...e};delete normalized.readyAt;delete normalized.source;
    const after=b.engine.consume(normalized);
    if(after.phase==='review'){incompatible++;continue;}
    b.trace.push(normalized);next.push(b);
   }
   branches=next;
   if(!uncertain&&branches.length===1)prefix=branches[0].engine.snapshot();
   audit.push({id:e.id,kind:e.kind,remaining:branches.length,incompatible});
  }
  last=e.t;
  if(!branches.length){mark('no_compatible_modeled_history');break;}
 }
 const view=s=>({phase:s.phase,pointId:s.pointId,attempt:s.attempt,server:s.server,serverTeam:s.serverTeam,serviceCourt:s.serviceCourt,nearTeam:s.nearTeam,sideMapConfirmed:s.sideMapConfirmed,ballId:s.ballId,points:s.points,games:s.games,sets:s.sets,tiebreak:s.tiebreak,receivingSide:s.receivingSide});
 const hypotheses=branches.map(b=>({choices:copy(b.choices),state:view(b.engine.snapshot()),confirmed:false,scoreEligible:false}));
 const distinct=new Set(hypotheses.map(h=>sig({points:h.state.points,games:h.state.games,sets:h.state.sets})));
 return {status:unknownResidual?'review':uncertain?'conditional':'verified_input_prefix',reason,officialScore:null,confirmedPrefix:view(prefix),hypotheses,unknownResidual,conditionalScoreConsensus:!unknownResidual&&hypotheses.length&&distinct.size===1?{points:hypotheses[0].state.points,games:hypotheses[0].state.games,sets:hypotheses[0].state.sets}:null,asOf:finite(asOf)?asOf:null,processedThrough:finite(last)?last:null,audit,scoreEligible:false,autonomousScoreCertified:false};
}
// Append-only input journal; delayed observations cause a fresh event-time
// reconstruction from the same immutable prefix (no in-place score edits).
function createPersistentGameState(config,options={}){
 const log=new Map();
 return {append(e){if(!e||typeof e.id!=='string'||!e.id)throw Error('invalid event id');const q=copy(e);if(log.has(q.id)&&sig(log.get(q.id))!==sig(q))throw Error('conflicting event id');log.set(q.id,q);},snapshot(asOf=Infinity){return replayPersistentGameState([...log.values()],config,{...options,asOf});},journal(){return [...log.values()].map(copy);}};
}
module.exports={replayPersistentGameState,createPersistentGameState};
