'use strict';
// Count original-source boundary reversals and possible exit crossings.
// Source geometry is uncertain; a candidate is not a detected contact.
// No manual winner or reference outcome used.
const fs=require('node:fs'),zlib=require('node:zlib'),readline=require('node:readline');
const {surfaceKinds,exitCandidate}=require('../../engine/vision/court-surface');
const inc=(c,k)=>c[k]=(c[k]??0)+1;
const stamp=t=>[Math.floor(t/3600),Math.floor(t/60)%60,Math.floor(t)%60].map(n=>String(n).padStart(2,'0')).join(':');
async function run(input,out){
 const counts={},events=[],last=new Map();let frames=0,source=0,run=[];
 for await(const line of readline.createInterface({input:fs.createReadStream(input).pipe(zlib.createGunzip()),crlfDelay:Infinity})){
  if(!line)continue;
  const r=JSON.parse(line);if(r.frame!==frames++)throw Error('frame gap');
  const p=r.modes?.['rate-aware']?.source?.p;
  if(!p)continue;source++;
  const q={t:r.t,xyz:p.xyz,track:JSON.stringify(p.trackIds??null),frame:r.frame};
  if(q.track==='null'){run=[];continue;}
  if(run.length&&(q.t-run.at(-1).t>.061||q.track!==run.at(-1).track))run=[];
  if(run.length){
   const ex=exitCandidate(run.at(-1),q);
   if(ex){inc(counts,'exit');events.push({...ex,range:[stamp(Math.max(0,ex.t-2)),stamp(ex.t+3)],frames:[run.at(-1).frame,q.frame]});}
  }
  run.push(q);if(run.length>3)run.shift();if(run.length!==3)continue;
  const [a,b,c]=run,dt=b.t-a.t,dt2=c.t-b.t;
  const v=b.xyz.map((x,j)=>(x-a.xyz[j])/dt),w=c.xyz.map((x,j)=>(x-b.xyz[j])/dt2);
  if(Math.hypot(...v)>45||Math.hypot(...w)>45)continue;
  for(const [axis,bound,sign] of [[0,0,-1],[0,10,1],[1,0,-1],[1,20,1]]){
   if(Math.abs(b.xyz[axis]-bound)>.25||v[axis]*sign<2||w[axis]*sign>-.5)continue;
   const key=axis+':'+bound;if(b.t-(last.get(key)??-Infinity)<.1)continue;last.set(key,b.t);
   const p=b.xyz.slice();p[axis]=bound===0?.0325:bound-.0325;
   const kinds=surfaceKinds(axis,p);inc(counts,kinds.slice().sort().join('+')||'unknown');
   events.push({t:b.t,range:[stamp(Math.max(0,b.t-2)),stamp(b.t+3)],axis,bound,xyz:b.xyz,kinds,frames:run.map(q=>q.frame),confirmed:false,scoreEligible:false});
  }
 }
 const result={frames,source,counts,events,confirmed:false,scoreEligible:false,limitations:['Only leading original stereo fragments with same local pair IDs and short gaps; incomplete source coverage.','Nominal court surface layout, not surveyed.','No independent identity or contact certificates.','Absence of candidates is not absence of events.']};
 fs.writeFileSync(out,JSON.stringify(result,null,2));console.log(JSON.stringify({frames,source,counts,examples:events.filter(e=>e.kinds?.includes('fence')||e.route).slice(0,12)}));
}
run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
