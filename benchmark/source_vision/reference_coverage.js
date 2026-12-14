'use strict';
// Reference-only audit; this module must never enter prediction or scoring inputs.
function auditReferenceCoverage(d){
 if(!Number.isFinite(d?.durationSeconds)||d.durationSeconds<=0||!Array.isArray(d.rows))throw Error('invalid reference');
 const jobs=[];let cursor=0;
 for(const r of d.rows){
  if(!Number.isFinite(r.start)||!Number.isFinite(r.end)||r.start<cursor||r.end<=r.start||r.end>d.durationSeconds)throw Error('invalid reference interval');
  if(r.start>cursor)jobs.push({start:cursor,end:r.start,kind:'unreviewed_interval',reason:'inventory_has_no_continuous_coverage'});
  // Existing historical winners must be freshly reviewed independently.
  const verified=r.reviewStatus==='independently_verified_point'&&typeof r.outcome?.teamId==='string'&&Array.isArray(r.outcome.evidence)&&r.outcome.evidence.length>=2;
  const noPoint=r.reviewStatus==='independently_verified_no_point';
  if(!verified&&!noPoint)jobs.push({start:r.start,end:r.end,kind:'review_episode',episodeId:r.id,reason:r.outcome?'historical_winner_requires_reverification':'outcome_unknown'});
  cursor=r.end;
 }
 if(cursor<d.durationSeconds)jobs.push({start:cursor,end:d.durationSeconds,kind:'unreviewed_interval',reason:'uncovered_recording_tail'});
 const sum=kind=>jobs.filter(j=>j.kind===kind).reduce((s,j)=>s+j.end-j.start,0);
 return {durationSeconds:d.durationSeconds,episodeCount:d.rows.length,reviewJobs:jobs,unreviewedSeconds:sum('unreviewed_interval'),unresolvedEpisodeSeconds:sum('review_episode'),referenceComplete:false,score:null,limitations:['Jobs are review intervals, not a count of actual missed points.','No independent video review was performed by this audit.']};
}
module.exports={auditReferenceCoverage};
