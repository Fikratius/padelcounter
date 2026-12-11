const {ctx,project,judge}=require('../real14/train-layout.js'), fs=require('fs');
const left=require('../real12/replay.json'), later=require('../real14/eval.json'), labels=require('./labels.json');
const p0=require('../real12/positions.json'), p1=fs.existsSync('real15/positions.json')?require('./positions.json'):{};
const source=require('../real10/full/track-54.json').tracks, refined=require('./refined.json');
const core=require('../real13/audit.json');
const earlier=require('../bulk/track.json').tracks;
const data=require('../real10/results.json');
const tR={22:[392.92,394.25],36:[676.65,677.90],52:[1020.25,1021.45]};
const fmt=x=>x?.decision?(x.decision.winnerSide===1?'дальней паре':'ближней паре'):'без решения';
function check(obs,r,rr,cent,from,to,hz){
 const r1={...rr,rate:hz,startframe:Math.round(from*50),endframe:Math.round(to*50)};
 const keep=obs.filter(q=>q.frame>=r1.startframe&&q.frame<=r1.endframe);
 const h=project({tracks:keep,positions:{...p0,...p1}},r1,.12,25);
 const out=judge(h.frames,h.cams);
 const earlier=out.decision&&out.decision.readyAt<cent-.22;
 return {verdict:out, premature:!!earlier, frames:h.frames, stats:{source:h.source,any:h.any,both:h.both,sourceWithoutPositions:h.source-h.sourceWithPositions}};
}
const votes=[];
for(const label of labels){
 const id=label.id, t=label.t,mid=(t[0]+t[1])/2, r=left.rows.find(x=>x.id===id);
 if(!r){
   const item=later.rows.find(x=>x.id===id), p=item.compare[25];
   votes.push({label,baseline:p.filtered,answer:p.filtered,exposure:p.stats,split:'negative'});
   continue;
 }
 const baseline=r.modes[.12]?.verdict??null;
 if(!tR[id]){
  const own=core.find(x=>x.id===id),pass=own?.trials[String(own.offset)];
  votes.push({label,baseline,answer:pass?{decision:pass.decision,abstention:pass.abstention}:baseline,exposure:pass?{source:pass.newDecisive,any:pass.any,both:pass.both}:r.modes[.12]?.stats,split:'prior'});
  continue;
 }
 const span=tR[id], rp=refined[id];
 const prefix=source.filter(x=>x.frame>=r.startframe&&x.t<span[0]);
 const variants={};
 for(const [delta, points] of Object.entries(rp.variants)){
   const obs=prefix.concat(points.filter(q=>q.accepted)).sort((a,b)=>a.t-b.t);
   const full=check(obs,r,r,mid,r.startframe/50,r.endframe/50+.6,25);
   const trim=check(obs,r,r,mid,r.startframe/50,r.endframe/50,25);
   // Examine only the reconstructed terminal interval at the higher Panasonic cadence.
   const terminal=check(points.filter(q=>q.accepted),r,r,mid,span[0],span[1],50);
   variants[delta]={full:{verdict:full.verdict,premature:full.premature,stats:full.stats},trim:{verdict:trim.verdict,premature:trim.premature,stats:trim.stats},terminal};
 }
 const d=variants[String(rp.offset)];
 votes.push({label,baseline,answer:d.full.verdict,exposure:d.terminal.stats,referenceOffset:rp.offset,variants,split:'fresh',premature:d.full.premature});
 console.log(id,fmt(baseline),fmt(d.trim.verdict),fmt(d.full.verdict),JSON.stringify(d.terminal.stats),Object.entries(variants).map(([k,x])=>[k,x.terminal.stats.both,fmt(x.full.verdict),x.full.verdict.events.map(e=>e.type)]));
}
fs.writeFileSync('real15/audit.json',JSON.stringify({format:'SWOOSH-cases-v15',hardware:{baseline:'.12 m',yaw:'±25°',height:'.76 m',cameras:'2+2'},labels:labels.map(x=>x.id),votes}));
