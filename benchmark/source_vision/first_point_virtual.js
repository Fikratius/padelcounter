'use strict';
// Targeted original measured pair consensus -> fixed virtual optics.
// Original coordinates used only to project rays. No winner used.
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),rl=require('node:readline');
const {optics,projectFrame}=require('./optical_recovery_full');
const {uniqueStereo,ray,valid}=require('../../engine/vision/ray-flight');
const {solve}=require('../../engine/vision/glass-ray-fit');
async function* records(p){for await(const s of rl.createInterface({input:fs.createReadStream(p).pipe(zlib.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
const norm=x=>Math.hypot(...x);
function agree(a,b){return a&&b&&a.frame===b.frame&&a.gopro_frame===b.gopro_frame&&JSON.stringify(a.rawIndices)===JSON.stringify(b.rawIndices)&&norm(a.xyz.map((x,j)=>x-b.xyz[j]))<.001;}
function fits(rows){
 // Candidate scanning is independent of terminal-time labels. Fit short
 // same-side net-adjacent ray arcs, compare a smooth flight and a kink.
 const out=[];
 for(let i=0;i<rows.length;i++){
  const t=rows[i].t;
  if(!rows[i].rayEvidence.length||!rows[i].nearNet)continue;
  const ss=rows.filter(q=>Math.abs(q.t-t)<=.20+1e-8).flatMap(q=>q.rayEvidence.filter(valid).map(r=>({t:q.t,arc:q.t<t?0:1,r:ray(r)})));
  const pre=ss.filter(s=>s.arc===0),post=ss.filter(s=>s.arc===1);
  if(new Set(pre.map(s=>s.t)).size<4||new Set(post.map(s=>s.t)).size<4)continue;
  const free=solve(ss,t,null,false),kink=solve(ss,t,null,true);
  for(const s of [-1,1]){
   const w={axis:1,p:10+s*.0325},q=solve(ss,t,w,true);
   if(!q||!free||!kink)continue;
   const [u,v]=q.velocity,p=q.position;
   if(p[0]<0||p[0]>10||p[2]<.0325||p[2]>.9||s*u[1]>=-1||s*v[1]<-.1||norm(u)>45||norm(v)>45||q.sigma>.25||q.chi>5||q.peak>8||free.cost-q.cost<20||kink.cost<q.cost-12)continue;
   out.push({t,side:s,xyz:p,preVelocity:u,postVelocity:v,freeCost:free.cost,netCost:q.cost,kinkCost:kink.cost,sigma:q.sigma,chi:q.chi,preFrames:new Set(pre.map(s=>s.t)).size,postFrames:new Set(post.map(s=>s.t)).size,confirmed:false,scoreEligible:false});
  }
 }
 return out;
}
async function run(archive,players,recovery,out,filter=null){
 const r=JSON.parse(fs.readFileSync(recovery)),a=new Map(r.variants['24'].paths.map(p=>[p.frame,p])),b=new Map(r.variants['48'].paths.map(p=>[p.frame,p]));
 const accepted=filter?new Set(JSON.parse(fs.readFileSync(filter)).lanes.one_mono.paths.map(p=>p.frame)):null;
 const api=optics(),cs=api.makeSwoosh14(.12,25),ps=[];
 for await(const q of records(players))if(q.t>=r.start-1&&q.t<=r.end+1)ps.push({...q,valid:q.players.length===4&&q.players.filter(x=>x.side===-1).length===2});
 const modes={base:[],consensus:[]},counts={frames:0,newPairs:0,disputed:0};
 for await(const row of records(path.join(archive,'source-and-virtual.jsonl.gz'))){
  if(row.t>r.end)break;if(row.t<r.start)continue;counts.frames++;
  const old=row.modes?.['rate-aware']?.source?.p;
  const pa=a.get(row.frame),pb=b.get(row.frame),p=agree(pa,pb)&&(!accepted||accepted.has(row.frame))?pa:null;
  if(!old&&p)counts.newPairs++;if(!old&&!p&&(pa||pb))counts.disputed++;
  const people=ps.reduce((a,b)=>Math.abs(a.t-row.t)<Math.abs(b.t-row.t)?a:b);
  for(const [name,q] of [['base',old],['consensus',old??p]]){
   const rs=q?projectFrame(api,cs,q.xyz,people,row.t).qualified:[];
   const st=uniqueStereo(rs);
   // Near-net selection derived solely from direction of the virtual rays
   // and reconstructed position when stereo is available.
   const nearNet=!!st&&Math.abs(st.xyz[1]-10)<1.6;
   modes[name].push({t:row.t,frame:row.frame,rayEvidence:rs,stereo:st?{xyz:st.xyz,sigma:st.sigma}:null,nearNet,newSource:!old&&!!q});
  }
 }
 const lanes={};
 for(const [name,rows] of Object.entries(modes)){
  const s=rows.filter(r=>r.stereo),gap=Math.max(...s.slice(1).map((r,i)=>r.t-s[i].t));
  lanes[name]={rayFrames:rows.filter(r=>r.rayEvidence.length).length,stereoFrames:s.length,maxStereoGap:gap,netFits:fits(rows),perSecond:{}};
  for(const r of rows){const k=Math.floor(r.t);const q=lanes[name].perSecond[k]??={ray:0,stereo:0};q.ray+=+!!r.rayEvidence.length;q.stereo+=+!!r.stereo;}
 }
 fs.writeFileSync(out,JSON.stringify({counts,lanes,modes,filter:filter?'one_mono':null,scoreEligible:false}));
 console.log(JSON.stringify({counts,lanes}));
}
run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
