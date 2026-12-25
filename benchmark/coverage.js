function coverageIndex(a,b,duration=4388.04){
 const clips=[...a.rows.map(r=>({id:r.id,start:r.startframe/50,end:r.endframe/50,tested:r.modes["0.12"].tested===true,frames:r.modes["0.12"].frames.length})),...b.rows.map(r=>({id:r.id,start:r.start,end:r.end,tested:Array.isArray(r.compare["25"].packed),frames:r.compare["25"].packed.length}))];
 const union=xs=>{const out=[];for(const x of xs.slice().sort((a,b)=>a.start-b.start)){const p=out.at(-1);if(p&&x.start<=p.end)p.end=Math.max(p.end,x.end);else out.push({start:x.start,end:x.end});}return out};
 const covered=union(clips.filter(r=>r.tested)),gaps=[];let cursor=0;
 for(const r of covered){if(r.start>cursor)gaps.push({start:cursor,end:r.start,status:"not_replayed"});cursor=r.end;}if(cursor<duration)gaps.push({start:cursor,end:duration,status:"not_replayed"});
 const seconds=xs=>xs.reduce((s,r)=>s+r.end-r.start,0);
 return {duration,clips,covered,gaps,coveredSeconds:seconds(covered),uncoveredSeconds:seconds(gaps),complete:gaps.length===0};
}

function partialReference(a,b){
 return {matchId:"padelvic-panasonic",clockId:"panasonic-seconds",complete:false,coordinateSystem:"physical-side-not-team",points:Object.entries(a.reference).filter(([id,r])=>[-1,1].includes(r.winner)).map(([id,r])=>({clipId:Number(id),t:r.t,winnerSide:r.winner,source:"prior manual review",note:r.reason})).sort((a,b)=>a.t-b.t),unresolved:[...Object.entries(a.reference).filter(([id,r])=>![-1,1].includes(r.winner)).map(([id,r])=>({clipId:Number(id),note:r.reason})),...b.rows.map(r=>({clipId:r.id,status:r.ref?.state??"unreviewed",note:r.ref?.note??null}))]};
}

function regressionReport(index,reference,events){
 if(reference.complete!==true||index.complete!==true)return {status:"incomplete",fullMatchPass:false,coveredSeconds:index.coveredSeconds,uncoveredSeconds:index.uncoveredSeconds,referencePoints:reference.points.length,automaticEvents:events.length};
 if(reference.points.some(p=>![0,1].includes(p.team))||events.some(e=>![0,1].includes(e.team)))throw Error("Full reference requires stable team IDs");
 const used=new Set();let correct=0,wrong=0,missed=0,ambiguous=0;
 for(const p of reference.points){const near=events.map((e,i)=>({e,i})).filter(({e})=>Math.abs(e.t-p.t)<=.75);if(!near.length){missed++;continue;}if(near.length!==1||used.has(near[0].i)||reference.points.some(q=>q!==p&&Math.abs(q.t-near[0].e.t)<=.75)){ambiguous++;continue;}used.add(near[0].i);if(near[0].e.team===p.team)correct++;else wrong++;}
 const extra=events.length-used.size;
 // A list of agreeing events is not sufficient to certify a match.
 // A clipped replay may never claim continuity on the basis of clip spans.
 const {evaluateMatch}=require('./match-benchmark');
 const metadata=!!reference.matchId&&!!reference.clockId&&reference.coordinateSystem==='stable-team'&&
   index.matchId===reference.matchId&&index.clockId===reference.clockId;
 const fullMatchPass=metadata&&index.continuousCertified===true&&
   !extra&&!wrong&&!missed&&!ambiguous&&correct>0&&evaluateMatch(reference,{
    matchId:index.matchId,clockId:index.clockId,coordinateSystem:'stable-team',
    rules:index.rules,points:events,coverage:index,complete:true
   }).fullMatchPass;
 return {status:"evaluated",fullMatchPass,correct,wrong,missed,ambiguous,extra};
}
module.exports={coverageIndex,partialReference,regressionReport};
