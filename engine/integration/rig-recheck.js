'use strict';
// Offline only. Re-run the original judge on another extraction of the same
// segment. Never merge votes, interpolate camera rays or edit awarded points.
const {isDeepStrictEqual:equal}=require('node:util');

function firstLaunch(r){
  const s=r.serve.restart?.previous??r.serve;
  return s.attempts?.[0].start??s.start;
}

function windows(first) {
  return first.rallies.flatMap((r,i)=>{
    if(r.reason!=='unknown_ending'||r.winnerSide!==null||r.credited)return [];
    const from=r.serve.observedUntil;
    // Protect the complete pre-serve formation interval, including retries.
    const next=first.rallies[i+1];
    const until=next?firstLaunch(next)-2.6:first.end;
    if(!(Number.isFinite(from)&&from>=r.start&&until>from&&until<=first.end))return [];
    return [{index:i,id:r.id,after:from,before:until}];
  });
}

// Replacement is atomic per tick across all four views. Single-camera
// splicing could invent a stereo pair that neither detector observed.
function selectFrames(primary,alternate,video,start,plan) {
  if(!primary.id||primary.id!==alternate.id||![primary,alternate].every(t=>
    t.fps===video.fps&&t.mount===video.mount&&t.frames.length===video.count))
    throw Error('incompatible track metadata');
  const edits=plan.map(w=>({...w,ticks:[],added:0,removed:0,changed:0}));
  let k=0;
  const frames=primary.frames.map((row,i)=>{
    const t=start+i/video.fps;
    while(k<edits.length&&t>=edits[k].before)k++;
    const region=edits[k];
    if(!region||t<=region.after)return row;
    const other=alternate.frames[i];
    if(equal(row,other))return row;
    if(![row,other].every(frame=>Array.isArray(frame)&&frame.length===4&&
        frame.every(p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite))))
      throw Error('one detection per view required');
    region.ticks.push(i);
    for(const [j,q] of other.entries()){
      const prev=row[j];
      if(!prev[2]&&q[2])region.added++;
      else if(prev[2]&&!q[2])region.removed++;
      else if(prev[2]&&q[2]&&!equal(prev,q))region.changed++;
    }
    return other;
  });
  return {tracks:{...primary,frames},edits};
}

function verifyRecheck(first,second,edits) {
  // The stricter setting applies to every pass, including the one that
  // unblocks a previously stale display. A plan is not itself evidence.
  if(['start','end','mountSide','nearTeam','allowLowConfidence'].some(k=>first[k]!==second[k])
    ||second.scoreEligible!==false||second.confirmed!==false||second.ordinaryPointCount!==0||
    second.officialPoints!==null)return 'different_board';
  if(first.rallies.length!==second.rallies.length)return 'segmentation_changed';
  for(const [i,r] of first.rallies.entries()){
    const s=second.rallies[i];
    if(s.id!==r.id||s.start!==r.start||!equal(r.serve,s.serve))return 'serve_changed';
    if(!second.allowLowConfidence&&s.confidence==='low'&&s.credited)return 'strict_violation';
    const edit=edits.find(w=>w.index===i&&w.ticks.length);
    if(!edit){
      if(r.winnerSide!==s.winnerSide||r.t!==s.t||r.reason!==s.reason||
         r.confidence!==s.confidence||!equal(r.evidence,s.evidence))return 'other_ending_changed';
      continue;
    }
    if(s.winnerSide===null){
      if(s.reason!=='unknown_ending')return 'new_conflict';
      continue;
    }
    if(r.reason!=='unknown_ending'||!(s.t>edit.after&&s.t<edit.before)||
       !s.evidence?.rayIds?.length)return 'unsupported_ending';
    const support=new Set(edit.ticks);
    if(!s.evidence.rayIds.some(id=>support.has(Number(id.split('/')[0]))))
      return 'no_replacement_support';
  }
  return null;
}
module.exports={windows,selectFrames,verifyRecheck};
