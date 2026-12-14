'use strict';
// Score-only state machine. Point winners, not service/height facts.
// Unknown point/side mapping freezes the continuous score, never silently
// drops a point. Strict referee keeps its independent journal.
const copy=x=>JSON.parse(JSON.stringify(x));
function createBasicScoreboard({started=false,nearTeam=null,rule='advantage',setsToWin=2}={}){
 if(!['advantage','golden'].includes(rule)||![1,2,3].includes(setsToWin)||![null,0,1].includes(nearTeam))throw Error('invalid score config');
 let points=[0,0],games=[0,0],sets=[0,0],setScores=[],tie=false,stale=!started||nearTeam===null,reason=stale?'unknown_start_or_teams':null,finished=false,last=-Infinity,seen=new Map(),balls=new Set(),awards=[];
 function snapshot(){return copy({status:finished?'finished':stale?'review':nearTeam===null?'await_side_map':'live',reason:reason??(nearTeam===null?'unknown_side_map':null),stale:stale||(!finished&&nearTeam===null),points:started?points:null,games:started?games:null,sets:started?sets:null,setScores,tiebreak:tie,nearTeam,pointCount:awards.length,pointResults:awards,fullRefereeCertified:false});}
 function freeze(why){stale=true;reason=why;return snapshot();}
 function submit(e){
  if(!e||typeof e.id!=='string'||!e.id||!Number.isFinite(e.t)||!Number.isFinite(e.readyAt)||e.readyAt<e.t)throw Error('invalid score event');
  const sig=JSON.stringify(e);
  if(seen.has(e.id))return seen.get(e.id)===sig?snapshot():freeze('conflicting_duplicate');
  seen.set(e.id,sig);
  if(e.t<=last)return freeze('out_of_order');last=e.t;
  if(stale||finished)return snapshot();
  if(e.kind==='coverage_gap'||e.kind==='unresolved_point')return freeze('unresolved_score_continuity');
  if(e.kind==='side_map'){
   if(![0,1].includes(e.nearTeam)||e.confirmed!==true||e.source!=='independent_verified_sensor'||!Array.isArray(e.proof)||!e.proof.length)return freeze('unknown_side_map');
   nearTeam=e.nearTeam;return snapshot();
  }
  if(e.status!=='ordinary_point_resolved'||e.source!=='ordinary_score_local_evidence'||e.confirmed!==true||e.scoreEligible!==true||!Array.isArray(e.proof)||!e.proof.length||![-1,1].includes(e.winnerSide)||typeof e.ballId!=='string'||!e.ballId)return freeze('unresolved_point');
  // ballId is the rally-specific ball association, not the physical
  // ball serial number reused for multiple rallies.
  if(balls.has(e.ballId))return freeze('duplicate_rally');
  balls.add(e.ballId);
  const team=e.winnerSide===-1?nearTeam:1-nearTeam;
  if(![0,1].includes(team)||nearTeam===null)return freeze('unknown_side_map');
  points[team]++;awards.push({id:e.id,t:e.t,team,reason:e.reason});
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
  // Do not assume observed side change just because rules expect it.
  if(change&&!finished)nearTeam=null;
  return snapshot();
 }
 return {submit,snapshot,freeze};
}
module.exports={createBasicScoreboard};
