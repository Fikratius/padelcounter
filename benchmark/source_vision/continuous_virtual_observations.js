'use strict';
// Match-wide direct ray and temporal recovery lanes. Keep uncertainty and
// simulated provenance; no reference labels, no actual product pixels.
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),readline=require('node:readline');
const {optics,projectFrame}=require('./optical_recovery_full');
const {uniqueStereo}=require('../../engine/vision/ray-flight');
const {fitAcross}=require('./multi_ray_bootstrap_audit');
async function* records(p){for await(const s of readline.createInterface({input:fs.createReadStream(p).pipe(zlib.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
function add(rows,p,kind){
 const prev=rows.at(-1),dt=prev?p.t-prev.t:Infinity;
 const serial=!prev?1:dt>.10+1e-8||Math.hypot(...p.xyz.map((x,j)=>x-prev.xyz[j]))>45*dt+.15?prev.serial+1:prev.serial;
 rows.push({...p,serial,track:kind+'-'+serial,confirmed:false,identityCertified:false,scoreEligible:false});
}
async function run(archive,players,out){
 const manifest=JSON.parse(fs.readFileSync(path.join(archive,'source-manifest.json'),'utf8'));
 const mountSide=Number(process.env.SWOOSH_MOUNT_SIDE??1),mountGap=Number(process.env.SWOOSH_MOUNT_GAP??.015),mountDepth=Number(process.env.SWOOSH_MOUNT_DEPTH??.06);
 const {camerasForMount}=require('../../engine/vision/observability');
 const geometry=camerasForMount(mountSide,mountGap,mountDepth),api=optics(),cs=api.makeSwoosh14(.12,25).map(c=>{
  const q=geometry.find(q=>q.side===c.s&&Math.sign(q.o[1])===Math.sign(c.position.y));
  if(!q)throw Error('camera geometry mismatch');
  return {...c,position:api.V(...q.o)};
 });
 const people=[];for await(const r of records(players))people.push({...r,valid:r.players.length===4&&r.players.filter(p=>p.side===-1).length===2});
 const direct=[],assisted=[],recent=[],counts={frames:0,mono:0,stereo:0,blind:0,strong:0,bootstrap:{}};
 let ix=0;
 for await(const row of records(path.join(archive,'source-and-virtual.jsonl.gz'))){
  if(row.frame!==counts.frames++)throw Error('frame gap');
  const t=row.t;while(ix+1<people.length&&Math.abs(people[ix+1].t-t)<=Math.abs(people[ix].t-t))ix++;
  const p=row.modes?.['rate-aware']?.source?.p;
  const rs=p?projectFrame(api,cs,p.xyz,people[ix],t).qualified:[];
  const readyAt=Math.max(t+.25+(manifest.sourceDelay??0),p?.readyAt??t);
  const f={t,readyAt,rayEvidence:rs};recent.push(f);while(recent.length&&t-recent[0].t>.50+1e-8)recent.shift();
  counts[rs.length===0?'blind':rs.length===1?'mono':'stereo']++;
  const q=uniqueStereo(rs);
  if(q){
   const b={t,xyz:q.xyz,sigma:q.sigma,readyAt,observed:true,modelAssisted:false,provenance:'virtual_raw_pair'};
   counts.strong++;add(direct,b,'direct');add(assisted,b,'assisted');
  }else if(rs.length){
   const r=fitAcross(recent);counts.bootstrap[r.status]=(counts.bootstrap[r.status]??0)+1;
   if(r.xyz)add(assisted,{t,xyz:r.xyz,sigma:r.sigma,readyAt:r.readyAt,observed:false,modelAssisted:true,provenance:'virtual_multi_ray_fit'},'assisted');
  }
 }
 if(counts.frames!==manifest.frames)throw Error('incomplete archive');
 fs.writeFileSync(out,JSON.stringify({mount:{side:mountSide,gap:mountGap,depth:mountDepth,geometry,measured:false},counts,direct,assisted,scoreEligible:false,limitations:['Full simulated ray archive, not actual sensor images.','Temporal fit conditional, not a measured point.','Track fragment IDs are not independently certified ball identity.']}));
 console.log(JSON.stringify({counts,direct:direct.length,assisted:assisted.length}));
}
run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
