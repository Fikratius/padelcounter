'use strict';
// Conservative envelope for a separated, airborne same-side ball state.
// Conditional physical exclusion of legal continuation, NOT a proof of
// identity, last hitter, coverage, or the absence of an external impulse.
const finite3=x=>Array.isArray(x)&&x.length===3&&x.every(Number.isFinite),R=.0325;
function evaluate({states,side,positionPad=.25,velocityPad=1.5,horizontalAccel=3,minDownwardAccel=6.5,netSeparation=.10}={}){
 if(![-1,1].includes(side)||!Array.isArray(states)||!states.length||states.some(s=>!finite3(s.xyz)||!finite3(s.velocity))||
  ![positionPad,velocityPad,horizontalAccel,minDownwardAccel,netSeparation].every(Number.isFinite)||positionPad<0||velocityPad<0||horizontalAccel<0||minDownwardAccel<=0||netSeparation<R)throw Error('invalid reachability envelope');
 const lo=j=>Math.min(...states.map(s=>s.xyz[j]))-positionPad,hi=j=>Math.max(...states.map(s=>s.xyz[j]))+positionPad;
 const vLo=j=>Math.min(...states.map(s=>s.velocity[j]))-velocityPad,vHi=j=>Math.max(...states.map(s=>s.velocity[j]))+velocityPad;
 const dMin=Math.min(...states.map(s=>side*(s.xyz[1]-10)))-positionPad,dMax=Math.max(...states.map(s=>side*(s.xyz[1]-10)))+positionPad;
 const vdMin=Math.min(...states.map(s=>side*s.velocity[1]))-velocityPad,vdMax=Math.max(...states.map(s=>side*s.velocity[1]))+velocityPad;
 const z=hi(2),vz=vHi(2);
 if(lo(2)<=R||dMin<=netSeparation||lo(0)<=R||hi(0)>=10-R||dMax>=10-R)return {status:'initial_state_not_separated',scoreEligible:false};
 const T=(vz+Math.sqrt(vz*vz+2*minDownwardAccel*(z-R)))/minDownwardAccel;
 const a=.5*horizontalAccel*T*T;
 // Lower bounds are concave and upper bounds convex in time. Their
 // extremum over [0,T] is at one endpoint. No need to sample trajectories.
 const bounds={
  netMin:Math.min(dMin,dMin+vdMin*T-a),
  rearMax:Math.max(dMax,dMax+vdMax*T+a),
  xMin:Math.min(lo(0),lo(0)+vLo(0)*T-a),
  xMax:Math.max(hi(0),hi(0)+vHi(0)*T+a),
  heightMax:z+Math.max(0,vz)**2/(2*minDownwardAccel),
  latestFloorAfter:T
 };
 const blockers=[];
 if(bounds.netMin<=netSeparation)blockers.push('possible_net_recontact_or_crossing');
 if(bounds.rearMax>=10-R)blockers.push('possible_own_rear_wall');
 if(bounds.xMin<=R||bounds.xMax>=10-R)blockers.push('possible_side_wall_or_around_post');
 if(T>1)blockers.push('long_extrapolation');
 return {status:blockers.length?'continuation_not_excluded':'own_floor_unavoidable_under_bounds',bounds,blockers,
  conditionalWinnerSide:blockers.length?null:-side,observedFloor:false,confirmed:false,scoreEligible:false,
  assumptions:['same_ball_and_last_hitter_unverified','no_new_external_impulse','bounded_acceleration_and_calibration','not_a_complete_rule_path_certificate']};
}
module.exports={evaluate};
