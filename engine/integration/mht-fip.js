'use strict';
const {createMHT}=require('../vision/mht-v2');
const {judgeRally}=require('../rally/fip-rally');
const {judgeService}=require('../rally/fip-service');
// V3 evidence adapter, not a new physics solver. The upstream sensor must
// establish event identity, legality and coverage independently of MHT.
function replayVerifiedPoint({frames=[],witnesses=[],lastHitter,ballId,coverageComplete=false,outsideAuthorized=null,service=null},{maxTimeError=.08,maxPositionError=.25,trackerFactory=createMHT,sourceDelay=0}={}){
 if(!(Number.isFinite(sourceDelay)&&sourceDelay>=0))throw Error('invalid source delay');
 const tracker=trackerFactory(),points=[];
 for(const f of frames){const p=tracker.step(f);if(p)points.push({...p,readyAt:p.readyAt+sourceDelay});}
 const review=reason=>({status:'review',winnerSide:null,reason});
 let decision=review('missing_verified_coverage'),accepted=0;
 const known=['cross_net','ground','wall','fence','net_ball','racket'];
 if(coverageComplete===true&&typeof ballId==='string'&&ballId&&[-1,1].includes(lastHitter)){
  const events=[];let failure=null;
  for(const w of witnesses){
   if(w.source!=='independent_verified_sensor'||w.confirmed!==true||w.ballId!==ballId||!Number.isFinite(w.t)||!Number.isFinite(w.readyAt)||w.readyAt<w.t||!known.includes(w.kind)||!Array.isArray(w.xyz)||w.xyz.length!==3||!w.xyz.every(Number.isFinite)){failure='unverified_witness';break;}
   const [x,y,z]=w.xyz,side=Math.sign(y-10);
   if(w.kind==='ground'&&(Math.abs(z-.0325)>.15||w.side!==side||Math.abs(y-10)<.15)){failure='ground_geometry_conflict';break;}
   if(w.kind==='net_ball'&&(Math.abs(y-10)>.2||z<0||z>1.05)){failure='net_geometry_conflict';break;}
   if(w.kind!=='net_ball'&&(![-1,1].includes(w.side)||side!==w.side)){failure='side_geometry_conflict';break;}
   const support=points.find(p=>Math.abs(p.t-w.t)<=maxTimeError+1e-9&&Math.hypot(...p.xyz.map((x,i)=>x-w.xyz[i]))<=maxPositionError&&p.readyAt<=w.readyAt);
   if(!support){failure='missing_track_support';break;}
   events.push({kind:w.kind,t:w.t,side:w.side,legalContact:w.legalContact,ballId,confirmed:true});
   accepted++;
  }
  if(failure)decision=review(failure);
  else if(!events.length)decision=review('missing_verified_events');
  else if(service&&judgeService(service).status!=='legal')decision=review('service_not_verified_legal');
  else decision=judgeRally({lastHitter,ballId,outsideAuthorized,events,coverageComplete:true});
 }
 return {decision,accepted,points,stats:tracker.stats()};
}
module.exports={replayVerifiedPoint};
