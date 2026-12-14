'use strict';
// Diagnostic only. Do not send these counterfactual events to the scoreboard.
const {groups}=require('../../engine/vision/event-history');
const {judgeRally}=require('../../engine/rally/fip-rally');
const fs=require('node:fs');
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
function audit(events){
 const gs=groups(events.map(e=>({...e,kind:e.contactKind??e.kind})));
 const byGroup=gs.map(g=>({start:g.start,alternatives:g.alternatives.map(e=>({kind:e.kind,t:e.t,side:e.side,xyz:e.xyz,sources:e.sources}))}));
 const outcomes=new Set(),details=[];
 // A possible ground contact alone is terminal only under specific preceding
 // live states. Evaluate both hitter sides and bounce counts, never infer them
 // from the historical winner. Other observed candidates remain unresolved.
 for(const g of gs)for(const e of g.alternatives.filter(e=>e.kind==='ground')){
  for(const lastHitter of [-1,1])for(const initialBounces of [0,1]){
   const d=judgeRally({lastHitter,initialBounces,initialCrossed:initialBounces===1,coverageComplete:true,ballId:'counterfactual',events:[{kind:'ground',t:e.t,side:e.side,ballId:'counterfactual',confirmed:true}]});
   const outcome=d.status==='terminal'?'winner:'+d.winnerSide:d.status;
   outcomes.add(outcome);details.push({t:e.t,side:e.side,lastHitter,initialBounces,outcome,reason:d.reason??null});
  }
 }
 return {rawCandidates:events.length,eventGroups:byGroup,conditionalGroundOutcomes:[...outcomes].sort(),groundStateTests:details,missingEvidence:['verified_match_start_and_roster','legal_serve','same_ball_identity','last_legal_hitter','prior_bounce_count','terminal_contact_verification','complete_rally_context'],scoreEligible:false,confirmed:false};
}
if(require.main===module){
 const [report,timeline,out]=process.argv.slice(2);
 const r=read(report),es=read(timeline).events;
 const rows=r.rows.filter(p=>p.referenceWinner!==null).map(p=>({id:p.id,terminalAnchor:p.terminalAnchor,...audit(es.filter(e=>e.kind==='contact_candidate'&&Math.abs(e.t-p.terminalAnchor)<=.75))}));
 fs.writeFileSync(out,JSON.stringify({mode:'counterfactual_diagnostic_not_inference',rows},null,2));
 for(const r of rows.filter(r=>[36,52].includes(r.id)))console.log(JSON.stringify(r));
}
module.exports={audit};
