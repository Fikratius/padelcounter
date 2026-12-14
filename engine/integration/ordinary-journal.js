'use strict';
// The journal receives explicit start/side observations, known missing
// points and *inputs* to the local outcome verifier. A vision hypothesis
// alone is neither a missing point nor a scoring event.
const {evaluate}=require('./rally-outcome');
const {replayBasicScore}=require('./basic-scoreboard');

const copy=x=>JSON.parse(JSON.stringify(x));
const text=x=>typeof x==='string'&&x.trim().length>0;
const validProof=p=>Array.isArray(p)&&p.length>0&&p.every(text);
const estimate=e=>e?.estimated===true||e?.mode==='estimated'||e?.source==='video_estimate';
function checkTime(e,asOf){
 if(!text(e?.id)||!Number.isFinite(e.t)||e.t<0||!Number.isFinite(e.readyAt)||e.readyAt<e.t||
    !(Number.isFinite(asOf)||asOf===Infinity)||e.readyAt>asOf)throw Error('invalid or unavailable ordinary event');
}

function createOrdinaryJournal(config={}){
 const settings={...config},history=[],active=new Map(),balls=new Map(),seen=new Set();
 let state={...replayBasicScore([],settings),pendingIds:[]},sealed=false;
 const snapshot=()=>copy(state);
 const journal=()=>copy(history);
 function freeze(reason='unresolved_score_continuity',blockedBy=null){
  if(!sealed){
   sealed=true;
   state={...state,status:'review',reason:text(reason)?reason:'unresolved_score_continuity',stale:true,blockedBy:blockedBy??state.blockedBy};
  }
  return snapshot();
 }
 function rebuild(){
  const rows=[...active.values()].sort((a,b)=>a.t-b.t);
  // Don't select an arbitrary winner for simultaneous events. Preserve the
  // last unambiguous prefix even if the second observation arrived late.
  const tie=rows.findIndex((e,i)=>e.t===rows[i+1]?.t);
  state=replayBasicScore(tie<0?rows:rows.slice(0,tie),settings);
  if(tie>=0&&!state.blockedBy)state={...state,status:'review',reason:'ambiguous_event_order',stale:true,blockedBy:rows[tie].id};
  const applied=new Set(state.pointResults.map(e=>e.id));
  state.pendingIds=rows.filter(e=>e.kind==='unresolved_point'||e.status==='ordinary_point_resolved'&&!applied.has(e.id)).map(e=>e.id);
 }
 function record(row,asOf){
  checkTime(row,asOf);
  // Rows are normalized by the methods below. Keep the superseded gap
  // in the audit history, so a delayed retry cannot reopen a repaired gap.
  const sig=JSON.stringify(row);
  if(sealed||seen.has(sig))return;
  const prior=active.get(row.id);
  if(prior){
   if(prior.kind!=='unresolved_point'||row.status!=='ordinary_point_resolved'||prior.ballId&&prior.ballId!==row.ballId){
    freeze('conflicting_duplicate',row.id);return;
   }
   // The video timestamp of an ending may be refined during review, but
   // the fix must not move this point across another point or a side map.
   for(const e of active.values())if(e!==prior&&(e.t-prior.t)*(e.t-row.t)<0){
    freeze('conflicting_repair_order',row.id);return;
   }
  }
  if(row.ballId&&balls.has(row.ballId)&&balls.get(row.ballId)!==row.id){
   freeze('duplicate_rally',row.id);return;
  }
  const saved=copy(row);
  seen.add(sig);history.push(saved);active.set(saved.id,saved);
  if(saved.ballId)balls.set(saved.ballId,saved.id);
  rebuild();
 }
 function submit(e,asOf=Infinity){
  const start=e?.kind==='match_start';
  if((!start&&e?.kind!=='side_map')||e.confirmed!==true||e.source!=='independent_verified_sensor'||
     estimate(e)||!validProof(e.proof)||(![0,1].includes(e.nearTeam)&&!(start&&e.nearTeam==null)))throw Error('unverified ordinary start or sides');
  const {kind,id,t,readyAt,confirmed,source,proof}=e;
  record({kind,id,t,readyAt,nearTeam:e.nearTeam??null,confirmed,source,proof},asOf);
  return snapshot();
 }
 function gapEvent(e,asOf){
  checkTime(e,asOf);
  if(estimate(e)||(e.kind!=null&&!['unresolved_point','closed_point'].includes(e.kind))||
     (typeof e.status==='string'&&e.status.endsWith('_candidate')))throw Error('expected a known missing point');
  if(e.ballId!=null&&!text(e.ballId))throw Error('invalid gap identity');
  return {kind:'unresolved_point',id:e.id,t:e.t,readyAt:e.readyAt,ballId:e.ballId??null};
 }
 function markGap(e,asOf=Infinity){
  // An unbounded interruption cannot be repaired by assigning one winner.
  if(e?.kind==='coverage_gap'){checkTime(e,asOf);return freeze('unresolved_score_continuity',e.id);}
  record(gapEvent(e,asOf),asOf);
  return snapshot();
 }
 function submitOutcome(input,asOf=Infinity){
  if(estimate(input))return {id:input.id,status:'review',reason:'estimate_not_evidence',winnerSide:null,confirmed:false,scoreEligible:false,applied:false,credited:false,scoreState:snapshot()};
  const q=evaluate({...input,asOf});
  const gap=input?.closedPoint==null?null:gapEvent(input.closedPoint,asOf);
  if(gap&&(gap.id!==q.id||gap.ballId&&input.ballId&&gap.ballId!==input.ballId))throw Error('mismatched closed point');
  if(gap&&!gap.ballId&&text(input.ballId))gap.ballId=input.ballId;
  const wasCredited=state.pointResults.some(p=>p.id===q.id);
  let credited=false;
  if(q.status==='ordinary_point_resolved'){
   if(!text(q.ballId)||!validProof(q.proof))throw Error('invalid ordinary point proof');
   record(q,asOf);
   credited=JSON.stringify(active.get(q.id))===JSON.stringify(q)&&state.pointResults.some(p=>p.id===q.id);
  }else if(gap)record(gap,asOf);
  // A local verdict may still be queued behind a gap. The UI can show its
  // reason but must only announce a new score on an actual journal change.
  return {...q,scoreEligible:credited,credited,applied:credited&&!wasCredited,scoreState:snapshot()};
 }
 return {submit,submitOutcome,markGap,freeze,snapshot,journal};
}
module.exports={createOrdinaryJournal};
