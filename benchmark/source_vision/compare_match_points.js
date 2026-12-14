'use strict';
// A separate blind reference ledger, never an input to tracking.
// Time matching is monotonic, one-to-one, and reports ambiguous matches.
function compare(reference,prediction,{tolerance=.75}={}){
 if(!(tolerance>0&&tolerance<=2)||!Array.isArray(reference.blocks)||!Array.isArray(reference.points)||!Array.isArray(prediction.points))throw Error('invalid ledgers');
 const valid=p=>Number.isFinite(p.t)&&p.t>=0&&typeof p.teamId==='string'&&p.teamId&&typeof p.id==='string'&&p.id;
 const verified=reference.points.filter(p=>p.verified===true&&valid(p)&&Array.isArray(p.evidence)&&p.evidence.length>=2&&p.teamMappingVerified===true).sort((a,b)=>a.t-b.t);
 const awarded=prediction.points.filter(p=>p.confirmed===true&&p.status==='terminal'&&valid(p)&&p.teamMappingVerified===true).sort((a,b)=>a.t-b.t);
 const ordered=xs=>new Set(xs.map(p=>p.id)).size===xs.length&&xs.every((p,i)=>!i||p.t>xs[i-1].t);
 if(!ordered(verified)||!ordered(awarded))throw Error('duplicate or unordered points');
 const blocks=reference.blocks;
 const complete=reference.complete===true&&reference.teamIdentityVerified===true&&Number.isFinite(reference.duration)&&reference.duration>0&&blocks.length>0&&blocks[0].start===0&&blocks.at(-1).end===reference.duration&&blocks.every((b,i)=>b.reviewed===true&&Number.isFinite(b.start)&&b.end>b.start&&(!i||b.start===blocks[i-1].end))&&verified.length===reference.points.length&&verified.length>0&&reference.finalScore!=null;
 const used=new Set(),rows=[];
 for(const p of verified){
  const candidates=awarded.filter(q=>!used.has(q.id)&&Math.abs(q.t-p.t)<=tolerance);
  if(candidates.length!==1||verified.filter(q=>candidates.some(z=>Math.abs(q.t-z.t)<=tolerance)).length>1){
   rows.push({referenceId:p.id,t:p.t,referenceTeam:p.teamId,predictionId:null,predictionTeam:null,status:candidates.length?'ambiguous':'missed'});continue;
  }
  const q=candidates[0];used.add(q.id);rows.push({referenceId:p.id,t:p.t,referenceTeam:p.teamId,predictionId:q.id,predictionTeam:q.teamId,status:p.teamId===q.teamId?'correct':'wrong_team'});
 }
 const unmatched=awarded.filter(q=>!used.has(q.id));
 const counts={verifiedReference:verified.length,confirmedPredictions:awarded.length,correct:rows.filter(r=>r.status==='correct').length,wrongTeam:rows.filter(r=>r.status==='wrong_team').length,missed:rows.filter(r=>r.status==='missed').length,ambiguous:rows.filter(r=>r.status==='ambiguous').length,unmatchedPredictions:unmatched.length};
 return {referenceComplete:complete,counts,rows,unmatchedPredictions:unmatched,realScore:complete?reference.finalScore:null,swooshScore:prediction.complete===true&&awarded.length===prediction.points.length?prediction.finalScore??null:null,accuracy:complete?counts.correct/verified.length:null,fullMatchPass:complete&&prediction.complete===true&&counts.correct===verified.length&&!unmatched.length&&prediction.finalScore!=null&&JSON.stringify(reference.finalScore)===JSON.stringify(prediction.finalScore)};
}
module.exports={compare};
if(require.main===module){const fs=require('node:fs');const a=JSON.parse(fs.readFileSync(process.argv[2])),b=JSON.parse(fs.readFileSync(process.argv[3]));const r=compare(a,b);if(process.argv[4])fs.writeFileSync(process.argv[4],JSON.stringify(r,null,2));console.log('POINT_COMPARISON '+JSON.stringify(r));}
