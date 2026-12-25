'use strict';
// Only the rules below are shared. Estimation and ordinary scoring have
// different constructors, input methods, histories and output provenance.
const copy=x=>JSON.parse(JSON.stringify(x));
const text=x=>typeof x==='string'&&x.trim().length>0;
const proof=p=>Array.isArray(p)&&p.length>0&&p.every(text);
const trusted=e=>!e.estimated&&e.mode!=='estimated'&&e.confirmed===true&&e.source==='independent_verified_sensor'&&proof(e.proof);
const canonical=x=>Array.isArray(x)?x.map(canonical):x&&typeof x==='object'
 ?Object.fromEntries(Object.keys(x).sort().map(k=>[k,canonical(x[k])])):x;
const signature=e=>JSON.stringify(canonical(e));

function formatPoints(points,tiebreak=false){
 if(points==null)return null;
 if(!Array.isArray(points)||points.length!==2||points.some(n=>!Number.isSafeInteger(n)||n<0))throw Error('invalid point totals');
 if(tiebreak)return points.map(String);
 if(points[0]>=3&&points[1]>=3)return points.map((n,i)=>n>points[1-i]?'AD':'40');
 return points.map(n=>['0','15','30','40'][Math.min(3,n)]);
}

function createScoreMachine({started=false,nearTeam=null,rule='advantage',setsToWin=2}={},estimated=false){
 if(typeof started!=='boolean'||!['advantage','golden'].includes(rule)||![1,2,3].includes(setsToWin)||![null,0,1].includes(nearTeam))throw Error('invalid score config');
 let points=[0,0],games=[0,0],sets=[0,0],tie=false,finished=false,last=-Infinity,reason=null;
 const setScores=[],seen=new Map(),balls=new Set(),awards=[];
 const provenance=estimated?{mode:'estimated',estimated:true,confirmed:false,scoreEligible:false}:{mode:'ordinary',estimated:false};
 function snapshot(){
  const status=reason?'review':finished?'finished':!started?'await_verified_start':nearTeam===null?'await_side_map':'live';
  return copy({...provenance,status,reason:reason??(!started?'unknown_start':nearTeam===null?'unknown_side_map':null),
   stale:!['live','finished'].includes(status),points:started?points:null,displayPoints:formatPoints(started?points:null,tie),
   games:started?games:null,sets:started?sets:null,setScores,tiebreak:tie,nearTeam,pointCount:awards.length,
   pointResults:awards,fullRefereeCertified:false});
 }
 function stop(why){reason??=why;return false;}
 function freeze(why='unresolved_score_continuity'){stop(text(why)?why:'unresolved_score_continuity');return snapshot();}
 function apply(e){
  if(!e||!text(e.id)||!Number.isFinite(e.t)||e.t<0||!Number.isFinite(e.readyAt)||e.readyAt<e.t)throw Error('invalid score event');
  if(reason)return false;
  const sig=signature(e);
  if(seen.has(e.id))return seen.get(e.id)===sig||stop('conflicting_duplicate');
  seen.set(e.id,sig);
  if(e.t<=last)return stop('out_of_order');
  last=e.t;
  if(finished)return stop('event_after_match_end');
  if(e.kind==='coverage_gap'||e.kind==='unresolved_point')return stop('unresolved_score_continuity');
  if(!estimated&&e.kind==='match_start'){
   if(!trusted(e)||![null,0,1].includes(e.nearTeam??null))return stop('unverified_match_start');
   if(started)return stop('duplicate_match_start');
   if(e.nearTeam!=null&&nearTeam!==null&&e.nearTeam!==nearTeam)return stop('conflicting_start_sides');
   started=true;nearTeam=e.nearTeam??nearTeam;return true;
  }
  if(!estimated&&e.kind==='side_map'){
   if(![0,1].includes(e.nearTeam)||!trusted(e))return stop('unknown_side_map');
   nearTeam=e.nearTeam;return true;
  }
  // Physical side mapping is a setup command in the experimental lane,
  // not a verified sensor fact or a scoring event. Permit initial binding
  // and explicit confirmation after the expected side change only.
  if(estimated&&e.kind==='side_map'){
   const observation=e.source==='player_appearance'&&nearTeam===null&&awards.length>0&&
      e.afterPoint===awards.at(-1).id&&e.firstSample>awards.at(-1).readyAt&&e.samples>=3;
   const a=awards.at(-1);
   if(nearTeam===null&&a&&e.nearTeam!==(a.winnerSide===-1?1-a.team:a.team))return stop('unexpected_estimated_side_change');
   if(!started||![0,1].includes(e.nearTeam)||(!observation&&e.source!=='user_game_setup')||
      e.confirmed!==false||e.scoreEligible!==false||nearTeam!==null&&nearTeam!==e.nearTeam)return stop('conflicting_estimated_side_map');
   nearTeam=e.nearTeam;return true;
  }
  const ordinary=e.status==='ordinary_point_resolved'&&e.source==='ordinary_score_local_evidence'&&e.confirmed===true&&e.scoreEligible===true&&!e.estimated&&e.mode!=='estimated';
  const estimate=e.kind==='estimate'&&e.confirmed===false&&e.scoreEligible===false&&e.source==='video_estimate';
  if(!(estimated?estimate:ordinary)||!proof(e.proof)||![-1,1].includes(e.winnerSide)||!text(e.ballId))return stop('unresolved_point');
  // A journal can retain this event and replay it after late start/side evidence.
  if(!started||nearTeam===null)return false;
  // ballId is the rally association. A physical ball may be reused.
  if(balls.has(e.ballId))return stop('duplicate_rally');
  balls.add(e.ballId);
  const team=e.winnerSide===-1?nearTeam:1-nearTeam;
  points[team]++;
  const details=estimated?{...provenance,source:e.source,winnerSide:e.winnerSide,ballId:e.ballId,readyAt:e.readyAt,proof:e.proof.slice()}:{};
  awards.push({id:e.id,t:e.t,team,reason:e.reason,...details});
  const total=points[0]+points[1],lead=points[team]-points[1-team];
  let change=false;
  if(tie){
   change=total%6===0;
   if(points[team]>=7&&lead>=2){games[team]++;sets[team]++;setScores.push(games.slice());games=[0,0];points=[0,0];tie=false;change=true;}
  }else if(points[team]>=4&&(lead>=2||(rule==='golden'&&total===7))){
   games[team]++;points=[0,0];change=(games[0]+games[1])%2===1;
   if(games[team]>=6&&games[team]-games[1-team]>=2){sets[team]++;setScores.push(games.slice());games=[0,0];}
   else if(games[0]===6&&games[1]===6)tie=true;
  }
  finished=sets[team]>=setsToWin;
  if(change&&!finished)nearTeam=null;
  return true;
 }
 function submit(e){
  if(!apply(e)&&!reason)stop(started?'unknown_side_map':'unknown_start');
  return snapshot();
 }
 return {apply,submit,snapshot,freeze,context:()=>({started,finished,reason,nearTeam,prior:awards.at(-1)})};
}

function createBasicScoreboard(config){
 const {submit,snapshot,freeze}=createScoreMachine(config);
 return {submit,snapshot,freeze};
}

// Stop at the first blocker. A later team observation cannot be applied
// backwards to an earlier point. The journal retains the entire suffix.
function replayBasicScore(events,config){
 const board=createScoreMachine(config);
 for(const e of events)if(!board.apply(e))return {...board.snapshot(),blockedBy:e.id};
 return {...board.snapshot(),blockedBy:null};
}

function createEstimatedScoreboard(config){
 const ends=config?.autoChangeEnds===true && config.started
  ? require('./observed-ends').createEndObserver(config.nearTeam) : null;
 const settings={...config},rows=new Map(),history=[],seen=new Set();
 let board=createScoreMachine(settings,true),sealed=false;
 function snapshot(){
  const q=board.snapshot(),applied=new Set(q.pointResults.map(e=>e.id));
  return {...q,...(ends?{endObserver:ends.report()}:{}),pendingIds:[...rows.values()].filter(e=>e.kind==='unresolved_point'||e.kind==='estimate'&&!applied.has(e.id)).map(e=>e.id)};
 }
 function freeze(reason){sealed=true;board.freeze(reason);return snapshot();}
 function rebuild(){
  board=createScoreMachine(settings,true);
  const ordered=[...rows.values()].sort((a,b)=>a.t-b.t);
  for(let i=0;i<ordered.length;i++){
   const e=ordered[i];
   if(e.t===ordered[i+1]?.t){board.freeze('ambiguous_event_order');break;}
   if(!board.apply(e)){if(!board.snapshot().reason)board.freeze('unresolved_score_continuity');break;}
  }
 }
 function record(e){
  if(!text(e.id)||!Number.isFinite(e.t)||e.t<0||!Number.isFinite(e.readyAt)||e.readyAt<e.t)throw Error('invalid estimate journal clock');
  if(sealed)return snapshot();
  const sig=signature(e);if(seen.has(sig))return snapshot();
  const prior=rows.get(e.id);
  if(prior){
   if(prior.kind!=='unresolved_point'||e.kind!=='estimate'||prior.ballId&&prior.ballId!==e.ballId)return freeze('conflicting_duplicate');
   if([...rows.values()].some(q=>q!==prior&&(q.t-prior.t)*(q.t-e.t)<=0))return freeze('conflicting_repair_order');
  }
  if(e.kind==='estimate'&&[...rows.values()].some(q=>q.id!==e.id&&q.ballId===e.ballId))return freeze('duplicate_rally');
  rows.set(e.id,copy(e));history.push(copy(e));seen.add(sig);rebuild();return snapshot();
 }
 function submitEstimate(e){
  if(!e||e.confirmed===true||e.scoreEligible===true||!text(e.reason)||!proof(e.proof)||!text(e.ballId)||![-1,1].includes(e.winnerSide))throw Error('invalid estimate');
  const {id,ballId,t,readyAt,winnerSide,reason,proof:p}=e;
  return record({kind:'estimate',source:'video_estimate',confirmed:false,scoreEligible:false,id,ballId,t,readyAt,winnerSide,reason,proof:p});
 }
 function markGap({id,t,readyAt,ballId=null,reason='unresolved_score_continuity'}){
  return record({kind:'unresolved_point',id,t,readyAt,ballId,reason});
 }
 function submitSideMap({id,t,readyAt,nearTeam}){
  if(![0,1].includes(nearTeam))throw Error('invalid estimated side map');
  return record({kind:'side_map',id,t,readyAt,nearTeam,source:'user_game_setup',confirmed:false,scoreEligible:false});
 }
 function observePlayers(p,t,asOf){
  if(!ends||sealed||!p)return;
  const e=ends.observe(p,t,asOf,board.context());
  if(e?.conflict)return freeze('unexpected_observed_side_change');
  if(e)return record(e);
 }
 return {submitEstimate,submitSideMap,observePlayers,markGap,freeze,snapshot,journal:()=>copy(history)};
}
module.exports={createBasicScoreboard,createEstimatedScoreboard,formatPoints,replayBasicScore};
