'use strict';
// A single offline event clock; compute windows are NOT point boundaries.
// Candidates never become referee witnesses. The producer of verified facts
// must establish provenance, coverage and identity independently of predictions.
const {createMatchEngine}=require('../rally/match');
const {judgeRally}=require('../rally/fip-rally');
const {judgeService}=require('../rally/fip-service');
const finite=Number.isFinite, side=x=>x===-1||x===1;
const canonical=x=>Array.isArray(x)?x.map(canonical):x&&typeof x==='object'?Object.fromEntries(Object.keys(x).sort().map(k=>[k,canonical(x[k])])):x;
const copy=x=>JSON.parse(JSON.stringify(x));
const signature=x=>JSON.stringify(canonical(x));
const trusted=e=>e.confirmed===true&&e.source==='independent_verified_sensor'&&Array.isArray(e.proof)&&e.proof.length>0&&e.proof.every(p=>typeof p==='string'&&p.trim().length>0);

function createEventTimeline(){
 const rows=new Map(),windows=[];
 function append(e){
  if(!e||typeof e.id!=='string'||!e.id||typeof e.kind!=='string'||!finite(e.t)||e.t<0||!finite(e.readyAt)||e.readyAt<e.t-1e-8)throw Error('invalid timeline event');
  const q=copy(e),prior=rows.get(q.id);
  if(prior&&signature(prior)!==signature(q))throw Error('conflicting event id '+q.id);
  if(!prior)rows.set(q.id,q);
 }
 function appendWindow(w){
  if(!w||!finite(w.start)||!finite(w.end)||w.start<0||w.end<w.start||!Array.isArray(w.events))throw Error('invalid compute window');
  windows.push({start:w.start,end:w.end,eventCount:w.events.length});
  for(const e of w.events)append(e);
 }
 function snapshot(){
  const events=[...rows.values()].sort((a,b)=>a.t-b.t||a.readyAt-b.readyAt||a.id.localeCompare(b.id));
  const delays=events.map(e=>e.readyAt-e.t);
  return {windows:copy(windows),events:copy(events),summary:{windows:windows.length,events:events.length,candidates:events.filter(e=>e.confirmed!==true).length,verifiedInputs:events.filter(trusted).length,invalidConfirmed:events.filter(e=>e.confirmed===true&&!trusted(e)).length,lateOver500ms:delays.filter(d=>d>.5+1e-8).length,maxLatency:delays.reduce((a,b)=>Math.max(a,b),0)}};
 }
 return {append,appendWindow,snapshot,replay:config=>replayMatchTimeline(snapshot().events,config)};
}

function replayMatchTimeline(events,config={}){
 if(!Array.isArray(events))throw Error('invalid match timeline');
 const audit=[],setScores=[],points=[];
 let rally=null,ended=false,priorVerified=-Infinity;
 const stateView=s=>({phase:s.phase,pointId:s.pointId,attempt:s.attempt,server:s.server,serverTeam:s.serverTeam,serviceCourt:s.serviceCourt,nearTeam:s.nearTeam,sideMapConfirmed:s.sideMapConfirmed,ballId:s.ballId,points:s.points.slice(),games:s.games.slice(),sets:s.sets.slice(),tiebreak:s.tiebreak,receivingSide:s.receivingSide});
 const result=(status,reason,state=null,complete=false)=>({status,reason,complete,score:complete?{sets:state.sets,setScores:copy(setScores)}:null,confirmedPrefix:state&&points.length?{sets:state.sets,games:state.games,points:state.points,setScores:copy(setScores)}:null,points:copy(points),audit:copy(audit),lastKnownState:state?stateView(state):null,openRally:rally?copy(rally):null,mode:'verified_input_replay',autonomousScoreCertified:false});
 // Initial roster, service order and start must be observed, not inferred from desired score.
 if(config.rosterVerified!==true||config.startVerified!==true)return result('review','unverified_match_start_or_roster');
 const ids=config.teamIds;
 if(!Array.isArray(ids)||ids.length!==2||ids[0]===ids[1]||ids.some(x=>typeof x!=='string'||!x))throw Error('invalid stable team ids');
 const engine=createMatchEngine(config),timeline=createEventTimeline();
 // Older recordings have no point/attempt fields (or null). Numeric
 // point IDs are one-based engine ordinals. A producer may instead use
 // an opaque ID, which must remain bound to one point across retries.
 const pointAliases=new Map();
 let aliasPoint=null,alias=null;
 function samePoint(id,ordinal){
  if(id==null)return true;
  if(typeof id==='number')return id===ordinal;
  if(typeof id!=='string'||!id.trim())return false;
  if(/^\d+$/.test(id))return Number(id)===ordinal;
  if(aliasPoint===ordinal&&id!==alias||pointAliases.has(id)&&pointAliases.get(id)!==ordinal)return false;
  pointAliases.set(id,ordinal);aliasPoint=ordinal;alias=id;return true;
 }
 for(const e of events)timeline.append(e);
 const ordered=timeline.snapshot().events;
 function stop(reason){return result('review',reason,engine.snapshot());}
 function consume(e,kind,extra={}){
  const before=engine.snapshot();
  const after=engine.consume({id:e.id+':'+kind,t:e.t,confirmed:true,kind,
   pointId:e.pointId==null?undefined:before.pointId,attempt:e.attempt==null?undefined:Number(e.attempt),...extra});
  if(after.pointId>before.pointId){
   const p=engine.journal().at(-1);
   points.push({id:String(p.pointId),t:p.t,teamId:ids[p.team],teamMappingVerified:true,confirmed:true,status:'terminal',reason:p.reason,scoreBefore:stateView(before),scoreAfter:stateView(after),evidence:extra.proof??e.proof});
   if(after.sets[p.team]>before.sets[p.team]){
    const games=before.games.slice();games[p.team]++;setScores.push(games);
   }
  }
  audit.push({id:e.id,kind,t:e.t,readyAt:e.readyAt,phase:after.phase,reason:after.reason,before:stateView(before),after:stateView(after)});
  return after;
 }
 for(const e of ordered){
  if(e.confirmed!==true)continue;
  if(!trusted(e))return stop('invalid_verified_provenance:'+e.id);
  if(e.t<=priorVerified)return stop('ambiguous_verified_event_order:'+e.id);
  priorVerified=e.t;
  if(ended)return stop('verified_event_after_match_end');
  const state=engine.snapshot();
  if(state.phase==='review')return stop(state.reason);
  if(e.kind==='coverage_gap')return stop('unresolved_coverage_gap:'+e.id);
  if(e.kind==='match_end'){
   if(state.phase!=='finished'||rally||e.coverageComplete!==true||!finite(config.duration)||config.duration<=0||!finite(e.coverageEnd)||Math.abs(e.coverageEnd-config.duration)>1e-6||e.t>config.duration)return stop('unverified_match_end');
   audit.push({id:e.id,kind:e.kind,t:e.t,readyAt:e.readyAt,before:stateView(state),after:stateView(state)});ended=true;continue;
  }
  if(state.phase==='finished')return stop('unexpected_event_after_finished_match');
  // Validate the association before interpreting any fact, including
  // contacts that are buffered rather than passed directly to consume().
  if(['serve','serve_facts','contact','rally_end'].includes(e.kind)){
   if(!samePoint(e.pointId,state.pointId))return stop('point_association_conflict:'+e.id);
   if(e.attempt!=null&&e.attempt!==state.attempt&&e.attempt!==String(state.attempt))
    return stop('attempt_association_conflict:'+e.id);
  }
  if(e.kind==='side_map'){
   if(state.phase!=='await_serve'||rally||![0,1].includes(e.nearTeam))return stop('side_mapping_outside_pause');
   if(consume(e,'side_map',{nearTeam:e.nearTeam}).phase==='review')return stop('team_mapping_conflict');
  }else if(e.kind==='serve'){
   if(rally)return stop('serve_before_rally_closed');
   if(consume(e,'serve',{playerId:e.playerId,court:e.court,ballId:e.ballId}).phase==='review')return stop('unexpected_serve');
   rally={ballId:e.ballId,serverSide:state.serverTeam===state.nearTeam?-1:1,serveTime:e.t,serveLegalAt:null,contacts:[],serveProof:e.proof};
  }else if(e.kind==='serve_facts'){
   if(!rally||state.phase!=='serve'||rally.ballId!==e.ballId||e.t<=rally.serveTime||!e.facts||typeof e.facts!=='object')return stop('missing_service_context');
   const d=judgeService({...e.facts,confirmed:true,coverageComplete:e.coverageComplete===true});
   if(d.status==='review')return stop(d.reason);
   const kind={legal:'serve_legal',fault:'serve_fault',let:'serve_let',server_point:'serve_point'}[d.status];
   if(!kind)return stop('unsupported_service_outcome');
   const proof=[...new Set([...rally.serveProof,...e.proof])];
   if(consume(e,kind,{ballId:e.ballId,proof}).phase==='review')return stop('invalid_service_transition');
   if(d.status==='legal'){rally.serveLegalAt=e.t;rally.serveProof=proof;}else rally=null;
  }else if(e.kind==='contact'){
   if(!rally||state.phase!=='rally'||e.ballId!==rally.ballId||e.t<=rally.serveLegalAt||typeof e.contactKind!=='string')return stop('contact_without_live_context');
   rally.contacts.push({id:e.id,t:e.t,kind:e.contactKind,side:e.side,ballId:e.ballId,confirmed:true,legalContact:e.legalContact,route:e.route,proof:e.proof,readyAt:e.readyAt,
    ...(e.pointId!=null?{pointId:e.pointId}:{}),...(e.attempt!=null?{attempt:e.attempt}:{})});
   audit.push({id:e.id,kind:'contact_observed',contactKind:e.contactKind,t:e.t,readyAt:e.readyAt,ballId:e.ballId,side:e.side,pointId:state.pointId,pendingAdjudication:true});
  }else if(e.kind==='rally_end'){
   if(!rally||state.phase!=='rally'||e.ballId!==rally.ballId||e.coverageComplete!==true)return stop('missing_complete_rally_context');
   const d=judgeRally({lastHitter:rally.serverSide,ballId:rally.ballId,initialBounces:1,initialCrossed:true,outsideAuthorized:config.outsideAuthorized??null,coverageComplete:true,events:rally.contacts});
   if(d.status!=='terminal'||!side(d.winnerSide))return stop(d.reason??'no_verified_terminal_contact');
   // The legal serve's first bounce is already accounted for. Contacts must
   // be ordered after that bounce, and the same-ball evidence must persist.
   for(const c of rally.contacts.filter(c=>c.t<d.t&&c.kind==='racket'&&c.legalContact===true)){
    if(consume(c,'legal_return',{ballId:c.ballId,fromSide:c.side}).phase==='review')return stop('invalid_return_context');
   }
   const proof=[...new Set([...rally.serveProof,...rally.contacts.filter(c=>c.t<=d.t).flatMap(c=>c.proof),...e.proof])];
   if(consume({...e,t:d.t},'terminal',{ballId:rally.ballId,winnerSide:d.winnerSide,reason:d.reason,proof}).phase==='review')return stop('invalid_terminal_transition');
   audit.push({id:e.id,kind:'rally_closed',t:e.t,readyAt:e.readyAt,terminalTime:d.t,pointId:state.pointId});rally=null;
  }else return stop('unsupported_verified_event:'+e.kind);
 }
 const state=engine.snapshot();
 return ended?result('complete',null,state,true):result('review',rally?'unresolved_rally':'missing_verified_match_end',state);
}
module.exports={createEventTimeline,replayMatchTimeline};
