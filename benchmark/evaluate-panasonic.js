'use strict';
const fs=require('node:fs'),{evaluateMatch}=require('./match-benchmark');
const [replayPath,coveragePath,refPath,output]=process.argv.slice(2);
if(!output)throw Error('Usage: node benchmark/evaluate-panasonic.js replay.json coverage.json reference.json report.json');
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const replay=read(replayPath),coverage=read(coveragePath);
const metadata={matchId:'padelvic-panasonic',clockId:'panasonic-seconds',coordinateSystem:'physical-side-not-team',complete:false,coverage:{duration:coverage.duration,coveredSeconds:coverage.coveredSeconds,uncoveredSeconds:coverage.uncoveredSeconds}};
const reports=[];
for(const mode of ['v2','adaptive','rate-aware']){
 const diagnostics=replay.rows.map(row=>{const c=coverage.clips.find(x=>x.id===row.id&&x.tested);if(!c)throw Error('missing coverage for '+row.id);const r=row.modes[mode];return {clipId:row.id,start:c.start,end:c.end,frames:row.frames,observed3D:r.observed3D,mono:r.mono,mht:r.mht,contacts:r.contacts,status:r.fip,reason:r.fipReason};});
 const legacy={...metadata,channel:'legacy-optical-'+mode,diagnostics,points:replay.rows.flatMap(row=>{const d=row.modes[mode].legacy;return d?[{clipId:row.id,t:d.t,readyAt:d.readyAt,winnerSide:d.winnerSide}]:[];})};
 if(replay.rows.some(row=>row.modes[mode].fip==='terminal'))throw Error('FIP terminal requires full journal adapter');
 const fip={...metadata,channel:'fip-verified-'+mode,diagnostics,points:[]};
 // Persist predictions before reading any answer key.
 for(const p of [legacy,fip]){const path=output.replace(/\.json$/, '')+'-'+p.channel+'.predictions.json';fs.writeFileSync(path,JSON.stringify(p,null,2)+'\n');reports.push(p);}
}
const ref=read(refPath);
const result={reports:reports.map(p=>evaluateMatch(ref,p)),limitations:['Archive physical sides only; no full match score or precision.','Legacy optical outcome is a separate provisional channel, not FIP-confirmed.','No original video decoding or independent complete point journal.']};
fs.writeFileSync(output,JSON.stringify(result,null,2)+'\n');console.log('MATCH_BENCHMARK '+JSON.stringify(result.reports.map(r=>({channel:r.channel,counts:r.counts,metrics:r.metrics,coverage:r.coverage,fullMatchPass:r.fullMatchPass}))));
