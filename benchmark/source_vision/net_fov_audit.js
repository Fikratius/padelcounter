'use strict';
// A/B audit of hard half selection against all four existing cameras.
// Diagnostic only: source positions are not certified ball truth.
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),readline=require('node:readline'),assert=require('node:assert/strict');
const {optics,projectFrame}=require('./optical_recovery_full');
const {geometry}=require('./latest_mht_score');
async function* records(p){
 for await(const line of readline.createInterface({input:fs.createReadStream(p).pipe(zlib.createGunzip()),crlfDelay:Infinity}))if(line)yield JSON.parse(line);
}
function bucket(){return {source:0,nominalAny:0,nominalStereo:0,allAny:0,allTwo:0,oppositeExtra:0,allIdealAny:0,nominalIdealAny:0,reason:{},crossPairQualified:0};}
function auditFrame(api,cameras,xyz,obs,t){
 const fresh=!!obs&&Math.abs(obs.t-t)<=.10+1e-8;
 const ps=fresh?obs.players.filter(p=>Array.isArray(p.xy)&&p.xy.length===2&&p.xy.every(Number.isFinite)).map(p=>({x:p.xy[1]-10,y:p.xy[0]-5,r:.25,h:1.75})):[];
 const q=api.V(xyz[1]-10,xyz[0]-5,xyz[2]);
 const qualify=k=>{
  if(!k.ok||k.px<4||k.fraction<.6)return false;
  const u=Math.round(k.q.u*api.W*8)/8,v=Math.round(k.q.v*api.H*8)/8;
  return u>=0&&u<api.W&&v>=0&&v<api.H;
 };
 const views=cameras.map(c=>{
  const a=api.observe(c,q,[]),b=api.observe(c,q,ps);
  const reason=!a.ok?(!a.q||a.q.u<0||a.q.u>1||a.q.v<0||a.q.v>1?'fov':'mesh'):!b.ok?'player':b.px<4?'sub4':b.fraction<.6?'partial':qualify(b)?'qualified':'pixel_edge';
  return {id:c.id,side:c.s,qualified:qualify(b),ideal:a.ok,reason};
 });
 const nominal=views.filter(c=>c.side===Math.sign(q.x));
 const n=nominal.filter(c=>c.qualified).length;
 // The legacy implementation is evaluated independently, frame by frame.
 assert.equal(n,projectFrame(api,cameras,xyz,obs,t).qualified.length,'legacy projection mismatch');
 const a=views.filter(c=>c.qualified);
 return {views,nominal,n,a,cross:a.some(c=>c.side===1)&&a.some(c=>c.side===-1)};
}
function update(b,f){
 const {views,nominal,n,a,cross}=f;
 b.source++;b.nominalAny+=+(n>0);b.nominalStereo+=+(n===2);b.allAny+=+(a.length>0);b.allTwo+=+(a.length>=2);
 b.oppositeExtra+=+(a.length>n);b.allIdealAny+=+views.some(c=>c.ideal);b.nominalIdealAny+=+nominal.some(c=>c.ideal);b.crossPairQualified+=+cross;
 for(const c of nominal)b.reason[c.reason]=(b.reason[c.reason]??0)+1;
}
async function audit(archive,out){
 const manifest=JSON.parse(fs.readFileSync(path.join(archive,'source-manifest.json'),'utf8'));
 const api=optics(),cameras=api.makeSwoosh14(.12,25);geometry(api,cameras);
 const people=[];for await(const p of records(path.join(archive,'panasonic-players.jsonl.gz')))people.push({...p,valid:p.players.length===4&&p.players.filter(q=>q.side===-1).length===2});
 const all=bucket(),near=bucket(),heights={'below_0.825':bucket(),'tape_to_1.2':bucket(),'above_1.2':bucket()};
 let idx=0,frames=0,previous=-Infinity;
 for await(const row of records(path.join(archive,'source-and-virtual.jsonl.gz'))){
  assert.equal(row.frame,frames++,'frame gap');assert(row.t>previous,'nonmonotonic source clock');previous=row.t;
  const xyz=row.modes?.['rate-aware']?.source?.p?.xyz;if(!xyz)continue;
  const t=row.t;while(idx+1<people.length&&Math.abs(people[idx+1].t-t)<=Math.abs(people[idx].t-t))idx++;
  const f=auditFrame(api,cameras,xyz,people[idx],t);
  update(all,f);
  if(Math.abs(xyz[1]-10)<=.5){update(near,f);update(heights[xyz[2]<.825?'below_0.825':xyz[2]<=1.2?'tape_to_1.2':'above_1.2'],f);}
 }
 assert.equal(frames,manifest.frames,'incomplete match');
 const report={frames,all,near,heights,limitations:['Virtual source hypotheses, not actual B0224 images.','Two qualified views are not necessarily an accepted triangulation.','Ideal visibility excludes players, but retains mesh and FOV.','No scoring or changes to tracker.']};
 fs.mkdirSync(path.dirname(out),{recursive:true});fs.writeFileSync(out,JSON.stringify(report,null,2)+'\n');return report;
}
module.exports={audit,auditFrame,update,bucket};
if(require.main===module){
 const [archive,out]=process.argv.slice(2);
 if(!archive||!out)throw Error('usage: node benchmark/source_vision/net_fov_audit.js ARCHIVE OUTPUT.json');
 audit(archive,out).then(r=>console.log(JSON.stringify(r))).catch(e=>{console.error(e);process.exitCode=1;});
}
