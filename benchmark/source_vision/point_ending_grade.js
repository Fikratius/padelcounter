'use strict';
// Reference used only AFTER inference. Author interval ends are not
// independent verified point labels, and include possible serve attempts.
const fs=require('node:fs');
const stamp=t=>[Math.floor(t/3600),Math.floor(t/60)%60,Math.floor(t)%60].map(n=>String(n).padStart(2,'0')).join(':');
function grade(events,reference){
 const rows=reference.rows,known=rows.filter(q=>q.outcome),unused=new Set(events.map(e=>e.id)),matched=[];
 for(const q of known){
  const t=q.outcome.terminalTime,e=events.filter(e=>unused.has(e.id)&&t>=e.start-.5&&t<=e.end+.5).sort((a,b)=>Math.abs(a.t-t)-Math.abs(b.t-t))[0];
  if(e)unused.delete(e.id);
  matched.push({id:q.id,timecode:stamp(t),referenceWinner:q.outcome.winnerSide,quality:q.outcome.quality,detected:!!e,candidate:e??null,winnerMatched:e?.winnerSide===q.outcome.winnerSide});
 }
 const candidates=events.map(e=>{
  const q=rows.filter(q=>q.end>=e.start-.5&&q.end<=e.end+.5).sort((a,b)=>Math.abs(a.end-e.t)-Math.abs(b.end-e.t))[0];
  return {id:e.id,range:[stamp(e.start),stamp(Math.ceil(e.end))],candidate:e,authorIntervalEnd:q?.id??null,authorEnd:q?.end??null,referenceKnown:!!q?.outcome,afterLabelCoverage:e.t>reference.uncoveredAfter};
 });
 return {candidates:events.length,historicalMatched:matched.filter(q=>q.detected).length,historicalTotal:known.length,winnerMatched:matched.filter(q=>q.winnerMatched).length,matchedAuthorEnds:candidates.filter(q=>q.authorIntervalEnd!==null).length,distinctAuthorEnds:new Set(candidates.map(q=>q.authorIntervalEnd).filter(q=>q!==null)).size,uncoveredCandidates:candidates.filter(q=>q.afterLabelCoverage).length,matched,candidateRows:candidates};
}
const [input,ref,out]=process.argv.slice(2),r=JSON.parse(fs.readFileSync(input)),reference=JSON.parse(fs.readFileSync(ref));
const result={strict:grade(r.strict.events,reference),relaxed:grade(r.relaxed.events,reference),referenceComplete:reference.referenceComplete,referenceRows:reference.rows.length,uncoveredAfter:reference.uncoveredAfter,limitations:['Historical physical-side labels are not freshly verified; #22 disputed.','Author interval ends may be service attempts, not points. No precision estimate for unlabeled tail.','Match rule: candidate interval overlaps terminal timestamp within 0.5s, one-to-one historical match. No winner guessed.']};
fs.writeFileSync(out,JSON.stringify(result,null,2));for(const k of ['strict','relaxed'])console.log(k,JSON.stringify(Object.fromEntries(Object.entries(result[k]).filter(([k])=>!['matched','candidateRows'].includes(k)))));
