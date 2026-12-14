'use strict';
// Reference-free proposals from the virtual MHT journal. Never count them
// as official points: a net fault may be a first service or a let, and
// incomplete rally context is explicitly retained.
const fs=require('node:fs'),zlib=require('node:zlib'),readline=require('node:readline');
const norm=x=>Math.hypot(...x),sub=(a,b)=>a.map((v,i)=>v-b[i]),side=y=>Math.sign(y-10);
const stamp=t=>[Math.floor(t/3600),Math.floor(t/60)%60,Math.floor(t)%60].map(n=>String(n).padStart(2,'0')).join(':');
function proposal(e,pre,post){
 if(!e||e.kind!=='net'||!Array.isArray(e.xyz)||Math.abs(e.xyz[1]-10)>.1||e.xyz[2]>.93||pre.length<3||post.length<3)return null;
 const s=side(pre[0].xyz[1]);if(![-1,1].includes(s)||pre.concat(post).some(p=>side(p.xyz[1])!==s||p.sigma>.35||p.observationIds.length!==2))return null;
 const rate=(a,b)=>sub(b.xyz,a.xyz).map(x=>x/(b.t-a.t)),a=rate(pre[0],pre.at(-1)),b=rate(post[0],post.at(-1));
 if(norm(a)>45||norm(b)>45||a[1]*s>=-2||b[1]*s<=.2||b[2]>=-.3)return null;
 if(Math.abs(pre.at(-1).xyz[1]-10)>.85||Math.abs(post[0].xyz[1]-10)>.85)return null;
 if(post.at(-1).xyz[2]>.28||Math.abs(post.at(-1).xyz[1]-10)>1.3)return null;
 if(pre.concat(post).some((p,i,all)=>i&&p.t-all[i-1].t>.25))return null;
 return {kind:'net_then_own_side_fall_candidate',t:e.t,range:[stamp(Math.max(0,e.t-2)),stamp(e.t+3)],conditionalLosingSide:s,conditionalWinnerSide:-s,observations:[...new Set(pre.concat(post).flatMap(p=>p.observationIds))],assumptions:['same_ball_unverified','last_hitter_assumed_from_incoming_direction','rally_or_serve_unknown','floor_contact_not_certified'],confirmed:false,scoreEligible:false};
}
async function run(input,out){
 const recent=[],events=new Map(),reports=[],counts={frames:0,observedSelectedStereo:0,netCandidates:0,conditionalTerminal:0};
 for await(const l of readline.createInterface({input:fs.createReadStream(input).pipe(zlib.createGunzip()),crlfDelay:Infinity})){
  if(!l)continue;
  const r=JSON.parse(l);if(r.frame!==counts.frames++)throw Error('frame gap');
  const ids=r.selectedIds.slice().sort().join('/');
  const alt=r.alternatives.find(a=>a.trackId===r.trackId&&a.observationIds.slice().sort().join('/')===ids);
  if(alt&&ids&&alt.observationIds.length===2&&Number.isFinite(alt.sigma)&&alt.sigma<=.35){
   recent.push({...alt,t:r.t});counts.observedSelectedStereo++;
  }
  for(const a of r.alternatives){
   const e=a.event;if(e?.kind!=='net'||!Number.isFinite(e.t)||e.t>r.t)continue;
   const k=a.trackId+':'+Math.round(e.t*25);if(!events.has(k))events.set(k,{e,trackId:a.trackId});
  }
  for(const [k,q] of events){
   if(r.t-q.e.t<.55)continue;
   const same=recent.filter(p=>p.trackId===q.trackId);
   const pre=same.filter(p=>p.t>=q.e.t-.35&&p.t<q.e.t-.005);
   const post=same.filter(p=>p.t>q.e.t+.005&&p.t<=q.e.t+.55);
   counts.netCandidates++;
   const p=proposal(q.e,pre,post);
   if(p&&!reports.some(x=>Math.abs(x.t-p.t)<.4)){reports.push(p);counts.conditionalTerminal++;}
   events.delete(k);
  }
  while(recent.length&&r.t-recent[0].t>1)recent.shift();
 }
 fs.writeFileSync(out,JSON.stringify({counts,proposals:reports,confirmedPoints:0,officialScore:null,limitations:['Only virtual selected stereo rays; local MHT track IDs are conditional.','Net hypotheses do not establish terminal ground contact or service attempt.','Reference outcomes not used in candidate generation.','Not a rally segmentation or point count.']},null,2));
 console.log(JSON.stringify({counts,proposals:reports}));
}
if(require.main===module)run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
module.exports={proposal};
