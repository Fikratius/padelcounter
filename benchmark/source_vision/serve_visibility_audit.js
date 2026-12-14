'use strict';
// Diagnostic direct triangulation of existing virtual projections. It does
// not use original source XYZ as a position input to the tracker, only for
// projection. No true sensor images and no winner/serve labels in association.
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),readline=require('node:readline');
const {optics,projectFrame}=require('./optical_recovery_full');
const {uniqueStereo}=require('../../engine/vision/ray-flight');
const inv=require('./reference_inventory.json');
async function* records(p){for await(const s of readline.createInterface({input:fs.createReadStream(p).pipe(zlib.createGunzip()),crlfDelay:Infinity}))if(s)yield JSON.parse(s);}
const inc=(c,k,n=1)=>c[k]=(c[k]??0)+n;
async function run(archive,players,out){
 const api=optics(),cs=api.makeSwoosh14(.12,25);
 const people=[];for await(const r of records(path.join(players,'panasonic-players.jsonl.gz')))people.push({...r,valid:r.players.length===4&&r.players.filter(p=>p.side===-1).length===2});
 const windows=inv.rows.map(q=>({id:q.id,start:q.start,counts:{},reasons:{}}));
 let ix=0,frames=0,prev=null,serial=0;
 const direct=[];
 for await(const row of records(path.join(archive,'source-and-virtual.jsonl.gz'))){
  if(row.frame!==frames++)throw Error('frame gap');
  const t=row.t;
  while(ix+1<people.length&&Math.abs(people[ix+1].t-t)<=Math.abs(people[ix].t-t))ix++;
  const obs=people[ix];
  const dense=Math.abs(obs.t-t)<=.12&&((ix>0&&obs.t-people[ix-1].t<=.21+1e-8)||(ix+1<people.length&&people[ix+1].t-obs.t<=.21+1e-8));
  if(!dense)continue;
  const p=row.modes?.['rate-aware']?.source?.p;
  const q=p?projectFrame(api,cs,p.xyz,obs,t):null;
  const raw=q?.qualified??[],s=uniqueStereo(raw);
  const serviceRegion=p&&Math.abs(p.xyz[1]-10)>=6.65&&p.xyz[2]>=.03&&p.xyz[2]<=1.35;
  for(const w of windows.filter(w=>Math.abs(t-w.start)<=1.2)){
   inc(w.counts,'frames');if(p)inc(w.counts,'source');if(raw.length)inc(w.counts,'visible');if(raw.length===2)inc(w.counts,'stereo');if(s)inc(w.counts,'strongStereo');
   if(serviceRegion){inc(w.counts,'sourceServiceRegion');if(raw.length)inc(w.counts,'visibleServiceRegion');if(s)inc(w.counts,'strongServiceRegion');for(const [k,n] of Object.entries(q.reason))inc(w.reasons,k,n);}
  }
  if(!s)continue;
  const dt=prev?t-prev.t:Infinity;
  if(!prev||dt>.061||Math.hypot(...s.xyz.map((x,j)=>x-prev.xyz[j]))>45*dt+.15)serial++;
  const d={t,xyz:s.xyz,track:'direct-'+serial,readyAt:Math.max(t+.55,p?.readyAt??t),observed:false,confirmed:false,scoreEligible:false};
  direct.push(d);prev=d;
 }
 fs.writeFileSync(path.join(out,'direct-virtual.json'),JSON.stringify(direct));
 const result={frames,directPositions:direct.length,windows:windows.filter(w=>w.counts.frames),scoreEligible:false,limitations:['Author start times used for grading only.','Direct virtual projections are not actual B0224 sensor pixels.','Track fragment IDs are conditional geometry associations.']};
 fs.writeFileSync(path.join(out,'visibility.json'),JSON.stringify(result,null,2));
 console.log(JSON.stringify(result));
}
run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
