'use strict';
// Basic score requires the decisive suffix, not a reconstruction of every
// service detail. Strict referee and precision outputs remain separate.
const {judgeRally}=require('../rally/fip-rally');
const finite=Number.isFinite,side=x=>x===-1||x===1;
const proof=p=>Array.isArray(p)&&p.length>0&&p.every(x=>typeof x==='string'&&x);
const witnessed=(e,asOf)=>e&&e.observed===true&&proof(e.proof)&&finite(e.t)&&finite(e.readyAt)&&e.readyAt>=e.t&&e.readyAt<=asOf;
function evaluate({id,ballId,live,paths,coverage,asOf=Infinity}={}){
 const review=(reason,extra={})=>({id,status:'review',reason,winnerSide:null,confirmed:false,scoreEligible:false,...extra});
 if(typeof id!=='string'||!id||typeof ballId!=='string'||!ballId||!(finite(asOf)||asOf===Infinity))return review('invalid_envelope');
 // Positive evidence of an actual ongoing rally, not mere serve departure.
 // A return/exchange witness need not establish the server's waist height.
 if(!witnessed(live,asOf)||live.ballId!==ballId||live.kind!=='live_exchange'||!side(live.lastHitter))return review('live_rally_not_established');
 if(!coverage||coverage.ballId!==ballId||coverage.complete!==true||coverage.start!==live.t||!finite(coverage.end)||coverage.end<=live.t||!finite(coverage.readyAt)||coverage.readyAt<coverage.end||coverage.readyAt>asOf||!proof(coverage.proof)||!Array.isArray(coverage.gaps)||coverage.gaps.length)return review('decisive_suffix_not_covered');
 if(!Array.isArray(paths)||!paths.length||paths.length>64)return review('missing_or_unbounded_alternatives');
 const outcomes=[];
 for(const p of paths){
  if(![0,1].includes(p.initialBounces)||typeof p.initialCrossed!=='boolean'||!Array.isArray(p.events)||!p.events.length||p.events.some((e,i)=>!witnessed(e,asOf)||e.ballId!==ballId||e.t<=live.t||e.t>coverage.end||i&&e.t<=p.events[i-1].t))return review('unresolved_suffix_observations');
  // Counterfactual rule evaluation only. Never export these internal
  // normalized events as certified referee observations.
  const r=judgeRally({lastHitter:live.lastHitter,ballId,initialBounces:p.initialBounces,initialCrossed:p.initialCrossed,coverageComplete:true,events:p.events.map(e=>({...e,confirmed:true})),outsideAuthorized:p.outsideAuthorized??null});
  if(r.status!=='terminal'||p.events.some(e=>e.t>r.t))return review('nonterminal_alternative');
  outcomes.push(r);
 }
 if(new Set(outcomes.map(q=>q.winnerSide)).size!==1)return review('conflicting_winners');
 const t=Math.max(...outcomes.map(q=>q.t));
 const decision={id,ballId,t,readyAt:Math.max(coverage.readyAt,live.readyAt,...paths.flatMap(p=>p.events.map(e=>e.readyAt))),winnerSide:outcomes[0].winnerSide,reason:outcomes.map(q=>q.reason).filter((x,i,a)=>a.indexOf(x)===i).join('/'),status:'ordinary_point_candidate',confirmed:false,scoreEligible:false,assumptions:['observed_live_exchange','complete_decisive_suffix','all_retained_paths_agree']};
 // Only locally verified sensor inputs may advance a confirmed ordinary
 // score. Unmeasured hypotheses stay advisory. This is not a full rule
 // certificate and cannot enter Match Intelligence's strict referee lane.
 const trusted=e=>e.source==='independent_verified_sensor'&&e.confirmed===true;
 if(trusted(live)&&trusted(coverage)&&paths.every(p=>p.events.every(trusted))&&coverage.alternativesComplete===true){
  decision.status='ordinary_point_resolved';decision.confirmed=true;decision.scoreEligible=true;
  decision.proof=[...new Set([...live.proof,...coverage.proof,...paths.flatMap(p=>p.events.flatMap(e=>e.proof))])];
  decision.source='ordinary_score_local_evidence';
 }
 return decision;
}
module.exports={evaluate};
