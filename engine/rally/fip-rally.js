'use strict';
// FIP 2026 rules 12–16: deterministic subset for an already live rally.
// Physical side is -1/+1; never infer a contact from a predicted trajectory.
// Callers must certify chronological, complete, same-ball observations.
function judgeRally({lastHitter,ballId,outsideAuthorized=null,events=[],coverageComplete=false,initialBounces=0,initialCrossed=false}={}){
 const side=s=>s===1||s===-1;
 const review=(reason,t=null)=>({status:'review',reason,t,winnerSide:null});
 if(!side(lastHitter)||typeof ballId!=='string'||!ballId||coverageComplete!==true)return review('missing_live_context');
 if(![0,1].includes(initialBounces)||typeof initialCrossed!=='boolean'||(initialBounces===1&&!initialCrossed))return review('invalid_initial_rally_context');
 let hitter=lastHitter,bounces=initialBounces,crossed=initialCrossed,last=-Infinity,outside=false;
 const win=(winnerSide,reason,e,rule)=>({status:'terminal',winnerSide,reason,t:e.t,rule,ballId});
 for(const e of events){
  if(!Number.isFinite(e.t)||e.t<=last||e.ballId!==ballId||e.confirmed!==true)return review('unverified_or_unordered_event',e.t);
  last=e.t;const receiver=-hitter;
  switch(e.kind){
   case 'cross_net':
    if(!side(e.side))return review('unknown_crossing_side',e.t);
    if(e.side===receiver)crossed=true;break;
   case 'net_ball':break;
   // A separately verified floor-wall corner counts as a good bounce
   // (14.1i). Uncertain order is not a verified corner.
   case 'corner':
   case 'ground':
    if(!side(e.side))return review('unknown_bounce_side',e.t);
    if(!bounces&&e.side===hitter)return win(receiver,'own_ground',e,'13.1l');
    if(bounces)return win(hitter,'second_bounce',e,'13.1c');
    bounces=1;crossed=true;break;
   case 'wall':
    if(!side(e.side))return review('unknown_wall_side',e.t);
    if(!bounces&&e.side===receiver)return win(receiver,'direct_opponent_wall',e,'13.1g-h');
    break;
   case 'fence':
    if(!side(e.side))return review('unknown_fence_side',e.t);
    if(!bounces)return win(receiver,'fence_before_legal_bounce',e,'13.1g-l');
    break;
   case 'racket':
    if(!side(e.side)||typeof e.legalContact!=='boolean')return review('unknown_racket_legality',e.t);
    if(!e.legalContact)return win(-e.side,'illegal_contact',e,'13');
    if(e.side===hitter)return win(receiver,'repeat_team_hit',e,'13.1i-o');
    if(!crossed&&!bounces)return review('missing_crossing_evidence',e.t);
    hitter=e.side;bounces=0;crossed=false;outside=false;break;
   case 'body_contact':
   case 'player_net_contact':
   case 'illegal_double_hit':
    if(!side(e.side))return review('unknown_offending_side',e.t);
    return win(-e.side,e.kind,e,'13');
   case 'exit':
    if(!bounces)return win(receiver,'exit_before_bounce',e,'13.1g');
    if(e.route==='end')return win(hitter,'end_wall_exit',e,'13.1d-e');
    if(!['side','door'].includes(e.route)||typeof outsideAuthorized!=='boolean')return review('unknown_outside_play',e.t);
    if(!outsideAuthorized)return win(hitter,'unauthorized_outside_exit',e,'13.1d');
    outside=true;break;
   case 'external_object':
    return win(bounces?hitter:receiver,'external_object',e,'13.1e/14.1d');
   case 'mesh_trapped':
   case 'wall_top_trapped':
    if(!bounces)return review('missing_legal_bounce',e.t);
    return win(hitter,e.kind,e,'15');
   default:return review('unsupported_event',e.t);
  }
 }
 return {status:'live',winnerSide:null,lastHitter:hitter,bounces,crossed,outside};
}
module.exports={judgeRally};
