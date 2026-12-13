'use strict';
const fs=require('node:fs');
function validateReference(d){
 if(!Number.isFinite(d.durationSeconds)||d.durationSeconds<=0||!Array.isArray(d.rows))throw Error('invalid reference');
 let end=-1;const ids=new Set();
 for(const r of d.rows){
  if(ids.has(r.id)||!Number.isFinite(r.start)||!Number.isFinite(r.end)||r.start<0||r.end<=r.start||r.start<end||r.end>d.durationSeconds)throw Error('bad reference interval '+r.id);
  ids.add(r.id);end=r.end;
  if(r.outcome&&(![-1,1].includes(r.outcome.winnerSide)||!Number.isFinite(r.outcome.terminalTime)||Math.abs(r.outcome.terminalTime-r.end)>2))throw Error('invalid historical outcome '+r.id);
 }
 const known=d.rows.filter(r=>r.outcome);
 const verified=d.rows.filter(r=>r.reviewStatus==='independently_verified_point'&&r.outcome?.teamId!=null&&Array.isArray(r.outcome.evidence)&&r.outcome.evidence.length>=2);
 const resolved=d.rows.filter(r=>r.reviewStatus==='independently_verified_no_point'||verified.includes(r));
 const tail=Math.max(0,d.durationSeconds-Math.max(0,end));
 const complete=d.referenceComplete===true&&d.authorInventoryComplete===true&&d.teamIdentityCertified===true&&resolved.length===d.rows.length&&tail<=1&&verified.length>0;
 return {rows:d.rows.length,historicalOrVerified:known.length,unresolved:d.rows.length-known.length,verifiedPoints:verified.length,independentlyResolved:resolved.length,lastIntervalEnd:end,uncoveredTailSeconds:tail,complete};
}
if(require.main===module){const d=JSON.parse(fs.readFileSync(process.argv[2]));const r=validateReference(d);console.log('INDEPENDENT_REFERENCE '+JSON.stringify(r));if(process.argv[3])fs.writeFileSync(process.argv[3],JSON.stringify(r,null,2));}
module.exports={validateReference};
