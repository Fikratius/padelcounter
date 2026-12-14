'use strict';
// Unify the offline behavior, virtual-ray and formation lanes without
// manufacturing verified inputs. A change of pairs blocks use of old team IDs.
const fs=require('node:fs');
const {createFormationEpochs}=require('../../engine/integration/formation-epochs');
const stamp=t=>[Math.floor(t/3600),Math.floor(t/60)%60,Math.floor(t)%60].map(x=>String(x).padStart(2,'0')).join(':');
function report(match,virtual,refined,formations,rayCounts){
 const epochs=createFormationEpochs();
 for(const f of formations)epochs.push(f);
 const epoch=epochs.report(),transition=epoch.events.find(e=>e.kind==='pair_reconfiguration_candidate');
 const events=[...epoch.events,...virtual.events].sort((a,b)=>a.t-b.t);
 let phase='unknown',pairing=null,pendingAttempt=null,unresolvedAttempts=0;
 const journal=[];
 for(const raw of events){
  let e={...raw};if(e.confirmed!==false)throw Error('unexpected verified event');
  const stale=transition&&e.t>=transition.lastPriorObservation;
  if(e.kind==='serve_candidate'){
   const q=refined.find(q=>q.t===e.t&&q.side===e.side);
   e={...e,initialTeamCandidate:e.conditionalTeam,conditionalTeam:stale?null:e.conditionalTeam,continuation:q?.continuation??null,incomingGuard:q?.incomingGuard??null};
   if(q?.incomingGuard?.status==='incoming_live_rally_alternative'){e.kind='incoming_rally_or_serve_review';}
   else if(q?.continuation?.status==='preparation_or_unresolved'){e.kind='preparation_or_unresolved_candidate';}
   else{if(pendingAttempt)unresolvedAttempts++;pendingAttempt=e.id;phase='serve_candidate';}
  }
  if(e.kind==='initial_formation_candidate'||e.kind==='pair_reconfiguration_candidate'||e.kind==='side_change_candidate'){
   pairing=e.formation;
   if(e.kind==='pair_reconfiguration_candidate'){if(pendingAttempt)unresolvedAttempts++;pendingAttempt=null;phase='session_boundary_review';}
  }
  if(e.kind==='rally_start_candidate'&&pendingAttempt===e.attemptId)phase='rally_candidate';
  if(e.kind==='pause_candidate')phase='pause_candidate';
  if(e.kind==='observed_motion_fragment'&&phase!=='rally_candidate')phase='motion_observed';
  if(['rally_end_candidate','unresolved_attempt_end'].includes(e.kind)){
   if(pendingAttempt===e.attemptId){unresolvedAttempts++;pendingAttempt=null;phase='unresolved_attempt_end';}
   else e={...e,kind:'unlinked_quiet_boundary'};
  }
  journal.push({...e,timecode:stamp(e.t),phase,offlineOnly:true,scoreEligible:false,officialScore:null});
 }
 if(pendingAttempt)unresolvedAttempts++;
 const q={duration:match.duration,frames:rayCounts.frames,playerSamples:match.playerSamples,rayCounts,
  counts:journal.reduce((a,e)=>(a[e.kind]=(a[e.kind]??0)+1,a),{}),epochs:epoch.events,unresolvedAttempts,officialScore:null,confirmedPoints:0,
  currentPairingCandidate:pairing,journal,scoreEligible:false,
  limitations:['Offline source-derived player boxes and projected virtual rays, not actual SWOOSH camera images.','Unverified player identity and serve/terminal events.','Formation reconfiguration is not proof of new match or reset time.','Former team assignments suppressed at uncertain session boundary.','No independent full score.']};
 return q;
}
function main(root,out){
 const read=n=>JSON.parse(fs.readFileSync(root+'/'+n,'utf8'));
 const rows=[...read('formation-epochs.json').samples,...read('formation-transition.json').samples];
 const fs2=[...new Map(rows.map(r=>[r.t,r])).values()].sort((a,b)=>a.t-b.t);
 const q=report(read('match.json'),read('virtual-understanding.json').direct,read('serve-refined.json').candidates,fs2,read('virtual-rays.json').counts);
 fs.writeFileSync(out,JSON.stringify(q,null,2));console.log(JSON.stringify({frames:q.frames,counts:q.counts,epochs:q.epochs,unresolvedAttempts:q.unresolvedAttempts,officialScore:q.officialScore}));
}
if(require.main===module)main(...process.argv.slice(2));
module.exports={report};
