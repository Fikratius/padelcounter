'use strict';
// Post-hoc only. No predictions enter the reference and no reference enters replay.js.
const path=require('node:path');
const fs=require('node:fs');
const {createHash}=require('node:crypto');
const {isDeepStrictEqual:equal}=require('node:util');
const out=process.argv[2];
const report=JSON.parse(fs.readFileSync(path.join(out,'report.json')));
const predictions=Object.entries(report.predictionSha256).map(([key,digest])=>{
  const data=fs.readFileSync(path.join(out,key+'.json'));
  if(createHash('sha256').update(data).digest('hex')!==digest)throw Error('prediction changed');
  return [key,JSON.parse(data)];
});
const ref=require('../twin/results/continuity-28/game28.refined.check.json');
const rows=ref.rows.filter(r=>r.event!=null);
if(rows.length!==ref.referencePoints)throw Error('incomplete historical game');
const stats={};
for(const [key,result] of predictions){
  if(result.start!==ref.start||result.end!==ref.end||result.nearTeam!==ref.nearTeam||
     result.rallies.length!==rows.length)throw Error('different setup or point count');
  let unknown=0,correctSides=0,correctCredits=0,low=0;
  for(const [i,row] of rows.entries()){
    const r=result.rallies[i];
    const matched=r.winnerSide===(row.referenceWinner==='top'?-1:1);
    if(r.winnerSide==null)unknown++;
    if(matched)correctSides++;
    if(r.confidence==='low')low++;
    if(r.credited&&matched&&equal(row.referencePoints,r.displayPoints)&&equal(row.referenceGames,r.games))
      correctCredits++;
  }
  stats[key]={unknown,correctSides,low,credited:result.estimatedScore.pointCount,correctCredits};
}
console.log(JSON.stringify({source:report.source,referenceSha256:ref.referenceSha256,
  referencePoints:rows.length,comparison:'ordered winners and states',timingVerified:false,
  developmentClip:true,physicalCapture:false,scoreEligible:false,stats},null,2));
