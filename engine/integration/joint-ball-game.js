'use strict';
// Joint diagnostic association: never turn a candidate or agreement into a witness.
const {judgeRally}=require('../rally/fip-rally');
const finite=Number.isFinite,side=x=>x===-1||x===1;
const copy=x=>JSON.parse(JSON.stringify(x));
const allowed=new Set(['cross_net','net_ball','ground','wall','fence','racket','body_contact','player_net_contact','illegal_double_hit','exit','external_object','mesh_trapped','wall_top_trapped']);
function evaluatePath(path,choice,asOf){
 const unknown=reason=>({status:'unknown',reason});
 if(!choice.prior||!side(choice.prior.receivingSide)||![0,1].includes(choice.prior.nearTeam)||!choice.prior.ballId)return unknown('missing_game_context');
 if(path.source!=='physical_hypothesis'||path.confirmed!==false||path.scoreEligible!==false||path.ballId!==choice.prior.ballId||path.association!=='conditional_same_ball')return unknown('ball_association_unresolved');
 if(!finite(path.readyAt)||path.readyAt>asOf||path.readyAt<choice.end||path.start!==choice.start||path.end!==choice.end)return unknown('unaligned_or_unavailable_path');
 if(!Array.isArray(path.observationIds)||!path.observationIds.length||path.observationIds.some(x=>typeof x!=='string'||!x)||new Set(path.observationIds).size!==path.observationIds.length)return unknown('missing_observation_provenance');
 if(path.coverageHypothesis!==true||!Array.isArray(path.events)||!path.events.length)return unknown('incomplete_physical_hypothesis');
 if(path.events.some((e,i)=>!finite(e.t)||e.t<path.start||e.t>path.end||i&&e.t<=path.events[i-1].t||!finite(e.readyAt)||e.readyAt<e.t||e.readyAt>path.readyAt||e.confirmed!==false||e.ballId!==path.ballId||!allowed.has(e.kind)||!Array.isArray(e.observationIds)||!e.observationIds.length||e.observationIds.some(x=>!path.observationIds.includes(x))))return unknown('invalid_physical_events');
 // Evaluate both plausible pre-gap bounce states unless independently known.
 // The existing FIP engine is invoked only on private counterfactual copies.
 const initial=Array.isArray(path.initialStates)?path.initialStates:null;
 if(!initial||!initial.length||initial.length>3||initial.some(s=>![0,1].includes(s.bounces)||typeof s.crossed!=='boolean'||s.bounces===1&&!s.crossed))return unknown('missing_initial_physical_context');
 const predicted=new Set(),details=[];let unresolved=false;
 const lastHitter=-choice.prior.receivingSide;
 for(const s of initial){
  const events=path.events.map(e=>({...e,confirmed:true}));
  const d=judgeRally({lastHitter,ballId:path.ballId,initialBounces:s.bounces,initialCrossed:s.crossed,outsideAuthorized:path.outsideAuthorized??null,coverageComplete:true,events});
  if(d.status==='terminal'&&side(d.winnerSide)){
   // Post-terminal events cannot be attributed to this same live rally.
   if(events.some(e=>e.t>d.t)){unresolved=true;continue;}
   const team=d.winnerSide===-1?choice.prior.nearTeam:1-choice.prior.nearTeam;
   predicted.add('team_'+team+'_point');details.push({outcome:'team_'+team+'_point',reason:d.reason,t:d.t});
  }else if(d.status==='live'&&side(d.lastHitter)){
   const outcome=d.lastHitter===lastHitter?'live_even_returns':'live_odd_returns';
   predicted.add(outcome);details.push({outcome,lastHitter:d.lastHitter,bounces:d.bounces,crossed:d.crossed});
  }else unresolved=true;
 }
 if(unresolved||!predicted.size)return {...unknown('unresolved_physical_rules'),outcomes:[...predicted],details};
 return {status:predicted.has(choice.outcome)?'compatible':'incompatible_conditional',outcomes:[...predicted],details};
}
function joinHypotheses(game,groups,{asOf=Infinity,maxPairs=4096}={}){
 if(!game||!Array.isArray(game.hypotheses)||!Array.isArray(groups)||!(finite(asOf)||asOf===Infinity)||!Number.isInteger(maxPairs)||maxPairs<1||maxPairs>65536)throw Error('invalid joint hypothesis inputs');
 const byGap=new Map(),pathIds=new Set();
 for(const g of groups){
  if(!g||typeof g.gapId!=='string'||!g.gapId||byGap.has(g.gapId)||!Array.isArray(g.paths))throw Error('invalid physical group');
  for(const p of g.paths){if(!p||typeof p.id!=='string'||!p.id||pathIds.has(p.id))throw Error('duplicate physical path id');pathIds.add(p.id);}
  byGap.set(g.gapId,g.paths);
 }
 const count=game.hypotheses.reduce((sum,h)=>sum+h.choices.reduce((n,c)=>n+(byGap.get(c.gapId)?.length??0),0),0);
 const base={officialScore:null,confirmedPrefix:copy(game.confirmedPrefix??null),unknownResidual:true,scoreEligible:false,autonomousScoreCertified:false,physicalFeedbackIsAdvisory:true};
 if(!game.hypotheses.length)return {...base,status:'blocked',reason:game.reason??'missing_game_hypotheses',hypotheses:[],physicalFeedback:[],pairCount:0};
 if(count>maxPairs)return {...base,status:'review',reason:'joint_pair_budget_exceeded',hypotheses:game.hypotheses.map(copy),physicalFeedback:[],pairCount:0};
 const feedback=new Map(),hypotheses=[];
 for(const [i,h] of game.hypotheses.entries()){
  const gaps=[];
  for(const c of h.choices){
   const paths=byGap.get(c.gapId)??[],evaluated=paths.map(p=>({pathId:p.id,...evaluatePath(p,c,asOf)}));
   for(const e of evaluated){
    if(!feedback.has(e.pathId))feedback.set(e.pathId,{pathId:e.pathId,compatible:[],incompatibleConditional:[],unknown:[]});
    const q=feedback.get(e.pathId),key=e.status==='compatible'?'compatible':e.status==='incompatible_conditional'?'incompatibleConditional':'unknown';
    q[key].push(i);
   }
   const compatible=evaluated.filter(e=>e.status==='compatible').length;
   const unresolved=evaluated.filter(e=>e.status==='unknown').length;
   // Count a gap once, not every correlated path or every repeated contact.
   gaps.push({gapId:c.gapId,outcome:c.outcome,status:compatible?'supported_conditionally':unresolved||!evaluated.length?'unknown':'no_modeled_support',paths:evaluated});
  }
  hypotheses.push({...copy(h),originalIndex:i,supportedGaps:gaps.filter(g=>g.status==='supported_conditionally').length,unsupportedGaps:gaps.filter(g=>g.status==='no_modeled_support').length,gaps,confirmed:false,scoreEligible:false});
 }
 hypotheses.sort((a,b)=>b.supportedGaps-a.supportedGaps||a.unsupportedGaps-b.unsupportedGaps||a.originalIndex-b.originalIndex);
 return {...base,status:'conditional',reason:'physical_agreement_is_not_verification',hypotheses,physicalFeedback:[...feedback.values()].map(q=>({...q,scoreEligible:false,hardPrune:false})),pairCount:count};
}
module.exports={joinHypotheses,evaluatePath};
