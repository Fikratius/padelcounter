'use strict';
const {runSwoosh}=require('../engine/index');
// Input is an observation manifest, not an annotated answer key. Segmentation
// and verified witnesses must come from an upstream sensor pipeline.
function predictMatch(doc,{mode='v2'}={}){
 if(!['v2','adaptive','rate-aware'].includes(mode))throw Error('unknown mode');
 for(const k of ['matchId','clockId'])if(typeof doc[k]!=='string'||!doc[k])throw Error('missing '+k);
 if(!['physical-side-not-team','stable-team'].includes(doc.coordinateSystem))throw Error('invalid coordinate system');
 if(!(Number.isFinite(doc.duration)&&doc.duration>0)||!Array.isArray(doc.segments))throw Error('invalid observation manifest');
 if(['reference','points','expectedScore','winnerSide'].some(k=>k in doc))throw Error('answer labels forbidden in inference input');
 let cursor=0,covered=0;const points=[],diagnostics=[],gaps=[];
 const ordered=doc.segments.slice().sort((a,b)=>a.start-b.start);
 for(const seg of ordered){
  if(!Number.isFinite(seg.start)||!Number.isFinite(seg.end)||seg.start<cursor||seg.end<=seg.start||seg.end>doc.duration||!Array.isArray(seg.frames)||['reference','points','winnerSide','expectedWinner','team'].some(k=>k in seg))throw Error('invalid or overlapping segment');
  if(seg.frames.some((f,i)=>!Number.isFinite(f.t)||f.t<seg.start||f.t>seg.end||(i&&f.t<=seg.frames[i-1].t)||!Array.isArray(f.candidates)||f.candidates.length>8))throw Error('invalid observation frames');
  if(seg.start>cursor)gaps.push({start:cursor,end:seg.start});
  cursor=seg.end;covered+=seg.end-seg.start;
  const verified=seg.verified??null;
  if(verified&&(!Array.isArray(verified.witnesses)||verified.witnesses.some(w=>!Number.isFinite(w.t)||w.t<seg.start||w.t>seg.end)))throw Error('witness outside segment');
  const q=runSwoosh({sourceFrames:seg.frames,sourceDelay:seg.sourceDelay??0,mode,verified});
  const d=q.fip,diag={clipId:seg.id??null,start:seg.start,end:seg.end,frames:seg.frames.length,candidateFrames:seg.frames.filter(f=>f.candidates.length).length,mht:q.mht.length,contacts:q.contacts.length,acceptedWitnesses:q.acceptedWitnesses,status:d.status,reason:d.reason??null};
  if(d.status==='terminal'){
   const readyAt=Math.max(d.t,...verified.witnesses.map(w=>w.readyAt));
   if(doc.coordinateSystem==='stable-team'&&![0,1].includes(seg.nearTeam)){diag.status='review';diag.reason='unknown_team_mapping';}
   else points.push({t:d.t,readyAt,clipId:seg.id??null,...(doc.coordinateSystem==='stable-team'?{team:d.winnerSide===-1?seg.nearTeam:1-seg.nearTeam}:{winnerSide:d.winnerSide})});
  }
  diagnostics.push(diag);
 }
 if(cursor<doc.duration)gaps.push({start:cursor,end:doc.duration});
 // Until a continuous sensor pipeline certifies coverage and point boundaries,
 // never claim complete prediction merely because a file spans the match.
 return {matchId:doc.matchId,clockId:doc.clockId,coordinateSystem:doc.coordinateSystem,rules:doc.rules,channel:'fip-verified-'+mode,complete:false,points,diagnostics,coverage:{duration:doc.duration,coveredSeconds:covered,uncoveredSeconds:doc.duration-covered,gaps,continuousCertified:false}};
}
module.exports={predictMatch};
if(require.main===module){
 const fs=require('node:fs'),[input,output,mode='v2']=process.argv.slice(2);
 if(!input||!output)throw Error('Usage: node benchmark/predict-match.js observations.json predictions.json [v2|adaptive|rate-aware]');
 fs.writeFileSync(output,JSON.stringify(predictMatch(JSON.parse(fs.readFileSync(input,'utf8')),{mode}),null,2)+'\n');
}
