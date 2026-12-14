'use strict';
// Conditional path evaluation. Distinct from verified-input score.
// Ordered same-ball observations and surveyed geometry are prerequisites
// for real adjudication; these functions do not manufacture witnesses.
const {judgeRally}=require('./fip-rally');
const {serviceBounce}=require('./contact-order');
const kinds={floor:'ground',outside_ground:'ground',reentry:'reentry',glass:'wall',fence:'fence',net:'net_ball',exit:'exit',corner:'corner',cross_net:'cross_net',racket:'racket'};
function lineFromContact({contact,box,positionErrorBound,clockErrorBound,velocityBound=45}={}){
 const fail=reason=>({status:'review',firstBounce:null,reason,confirmed:false,scoreEligible:false});
 if(!contact||!Array.isArray(contact.xyz)||contact.xyz.length!==3||!contact.xyz.every(Number.isFinite)||!['ground','floor'].includes(contact.kind))return fail('missing_floor_contact');
 if(![positionErrorBound,clockErrorBound,velocityBound].every(Number.isFinite)||positionErrorBound<0||clockErrorBound<0||velocityBound<0)return fail('missing_error_bounds');
 const e=positionErrorBound+clockErrorBound*velocityBound;
 // No radius expansion: the service rule concerns the actual floor contact.
 const x=contact.xyz[0],y=contact.xyz[1];
 return {...serviceBounce({contactX:[x-e,x+e],contactY:[y-e,y+e],box}),contactX:[x-e,x+e],contactY:[y-e,y+e],errorBound:e,geometryCertified:false};
}
function interpret(events,{lastHitter,initialBounces=0,initialCrossed=false,outsideAuthorized=null}={}){
 if(![-1,1].includes(lastHitter)||!Array.isArray(events)||!events.length||events.some((e,i)=>!Number.isFinite(e.t)||i&&e.t<=events[i-1].t||!kinds[e.kind]||!Array.isArray(e.xyz)||e.xyz.length!==3||!e.xyz.every(Number.isFinite)))return {status:'review',reason:'invalid_path_context',confirmed:false,scoreEligible:false};
 let h=lastHitter,bounced=initialBounces>0;const shots=new Set(),mapped=[];
 for(const e of events){
  const side=e.side??Math.sign(e.xyz[1]-10),kind=kinds[e.kind];
  if(kind==='reentry')continue;
  if(kind!=='exit'&&![-1,1].includes(side))return {status:'review',reason:'unknown_event_side',confirmed:false,scoreEligible:false};
  if(kind==='wall'&&side===h&&!bounced)shots.add('contrapared_candidate');
  if(kind==='fence'&&bounced&&side===-h)shots.add('bounce_then_mesh_candidate');
  if(kind==='exit'&&bounced)shots.add(e.route==='end'?'por_cuatro_candidate':e.route==='side'?'por_tres_candidate':'door_exit_candidate');
  if(kind==='ground'||kind==='corner')bounced=true;
  if(kind==='racket'){h=side;bounced=false;}
  // Explicit counterfactual only. Never feed these mapped events to the
  // match timeline. The rule calculation assumes each hypothesis is true.
  mapped.push({kind,t:e.t,side,route:e.route,legalContact:e.legalContact,ballId:'counterfactual',confirmed:true});
 }
 const r=judgeRally({lastHitter,initialBounces,initialCrossed,outsideAuthorized,coverageComplete:true,ballId:'counterfactual',events:mapped});
 return {status:'conditional',hypotheticalWinnerSide:r.winnerSide,decision:r.status,reason:r.reason??null,shotCandidates:[...shots],confirmed:false,scoreEligible:false};
}
function compareOrders(paths,context){
 const evaluated=paths.map(p=>interpret(p,context));
 const outcomes=[...new Set(evaluated.map(x=>x.hypotheticalWinnerSide??null))];
 return {status:outcomes.length===1&&outcomes[0]!==null?'conditional_consensus':'unresolved',outcomes,paths:evaluated,confirmed:false,scoreEligible:false};
}
module.exports={lineFromContact,interpret,compareOrders};
