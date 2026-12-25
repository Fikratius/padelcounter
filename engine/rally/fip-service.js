'use strict';
// FIP 2026 rules 6–9, normalized verified service facts.
// Undefined facts remain unknown; booleans are supplied by observation adapters.
const {lineFromContact}=require('./physical-path');
function judgeService(f={}){
 const review=reason=>({status:'review',reason});
 const result=(status,rule,reason)=>({status,rule,reason});
 if(f.coverageComplete!==true||f.confirmed!==true)return review('unverified_service');
 if(f.receiverReady===false&&f.receiverAttemptedReturn===false)return result('let','9.2a','receiver_not_ready');
 if(f.receiverReady!==true&&f.receiverAttemptedReturn!==true)return review('receiver_readiness_unknown');
 // FIP 2026 Rule 6.2: the ball must remain within the server's box
 // between the preparatory bounce and contact. Separate from bounce position.
 const checks=['feetLegal','preHitBounceLegal','preHitBallInBox','heightLegal','footGrounded'];
 if(f.missedIntentionalSwing===true)return result('fault','7.1b','missed_swing');
 if(checks.some(k=>f[k]===false))return result('fault','7.1a','illegal_service_motion');
 if(checks.some(k=>f[k]!==true)||f.missedIntentionalSwing!==false)return review('service_motion_unknown');
 if(f.netTouched!==true&&f.netTouched!==false)return review('net_contact_unknown');
 // Rule 9.1b supersedes the usual player-contact outcome.
 if(f.netTouched&&f.playerHitAfterNet===true)return result('let','9.1b','net_then_player');
 if(f.netTouched&&f.playerHitAfterNet!==false)return review('post_net_contact_unknown');
 if(f.serverTeamBodyHit===true)return result('fault','7.1d','server_team_contact');
 if(f.serverTeamBodyHit!==false)return review('server_team_contact_unknown');
 if(f.receiverHitBeforeBounce===true&&!f.netTouched)return result('server_point','8.5','receiver_contact_before_bounce');
 if(f.receiverHitBeforeBounce!==false)return review('receiver_contact_unknown');
 // Optional geometry adapter. Survey and measured contact certificates
 // must come from the verified input producer, never from an MHT forecast.
 if(f.firstBounceGeometry!==undefined){
  const g=f.firstBounceGeometry;
  if(!g||g.surveyCertified!==true||g.contactCertified!==true)return review('uncertified_line_geometry');
  const q=lineFromContact(g);
  if(q.firstBounce===null)return review('unresolved_service_line');
  if(f.firstBounce!==undefined&&f.firstBounce!==null&&f.firstBounce!==q.firstBounce)return review('conflicting_service_line_facts');
  f={...f,firstBounce:q.firstBounce};
 }
 if(f.firstBounce==='own'||f.firstBounce==='wrong_box')return result('fault','7.1c','wrong_service_bounce');
 if(f.firstBounce!=='correct_box')return review('first_bounce_unknown');
 if(f.fenceBeforeSecondBounce===true)return result('fault','7.1e','service_fence');
 if(f.fenceBeforeSecondBounce!==false)return review('fence_outcome_unknown');
 if(f.directDoorExit===true){
  if(f.outsideAuthorized===false)return result('fault','7.1f','door_exit');
  if(f.outsideAuthorized!==true)return review('outside_authorization_unknown');
 }else if(f.directDoorExit!==false)return review('door_exit_unknown');
 return f.netTouched?result('let','9.1a','net_service'):result('legal','6-8','valid_service');
}
module.exports={judgeService};
