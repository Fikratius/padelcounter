'use strict';
const fs=require('node:fs');
const {estimateGame}=require('../../engine/integration/end-court-game');
const [input,near,output,policy,...extra]=process.argv.slice(2);
if(!input||!['0','1'].includes(near)||!output||extra.length||(policy&&policy!=='--defer-low'))
 throw Error('usage: node end_court_game.js pixels.json nearTeam(0|1) output.json [--defer-low]');
const data=JSON.parse(fs.readFileSync(input,'utf8'));
const out=estimateGame(data,{nearTeam:Number(near),sessionId:'court/'+data.start,allowLowConfidence:!policy});
fs.writeFileSync(output,JSON.stringify(out,null,2)+'\n');
console.table(out.rallies.map(r=>({start:r.start,end:r.t,reason:r.reason,
 side:r.winnerSide,confidence:r.confidence,credited:r.credited,points:r.displayPoints.join(':'),games:r.games.join(':')})));
console.log({complete:out.complete,ordinaryPointCount:out.ordinaryPointCount,officialPoints:out.officialPoints});
