'use strict';
// Four physical camera models, same-side stereo; source and generated
// truth kept separate. No inferred source samples become camera rays.
const fs=require('node:fs'),path=require('node:path');
const {standAPI,geom,classify}=require('../../research/optics-lab/sweep');
const {pair,cfg,id}=require('../../research/optics-lab/asymmetric');
const {packetCandidates,contactCandidates}=require('../../engine/index');
const {createMHT,createRateAwareMHT}=require('../../engine/vision/mht-v2');
const root=path.resolve(__dirname,'../..');
const api=standAPI(fs.readFileSync(path.join(root,'src/blocks/01-runtime.js'),'utf8'));
const profile=require('./original-profile.json');
const originalConfig=cfg(profile.baselineMeters,profile.width,profile.hfov,profile.yawDegrees,profile.width,profile.hfov,profile.yawDegrees);
// Hardware comparisons are opt-in, never the default validation profile.
const configs=process.env.SWOOSH_OPTICS_RESEARCH==='1'?[originalConfig,cfg(.3,2560,110,0,2560,110,0),cfg(.3,3840,130,0,3840,130,0)]:[originalConfig];
const testFps=process.env.SWOOSH_OPTICS_RESEARCH==='1'?[60,120,240]:profile.simulationFps;
const vec=p=>({x:p[1]-10,y:p[0]-5,z:p[2]});
const norm=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]));
function noise(i,j,k){let x=Math.imul(i+1,0x9e3779b1)^Math.imul(j+1,0x85ebca6b)^Math.imul(k+1,0xc2b2ae35);x=Math.imul(x^(x>>>16),0x7feb352d);return 2*((x^(x>>>16))>>>0)/4294967296-1;}
function project(cam,o,i,j,amp){
 const l=cam.lens,q=x=>Math.round(x*8)/8,u=q(l.width/2+l.fx*o.h/o.d+amp*noise(i,j,0)),v=q(l.imageHeight/2-l.fy*o.z/o.d+amp*noise(i,j,1));
 if(u<0||u>l.width||v<0||v>l.imageHeight)return null;
 const h=(u-l.width/2)/l.fx,z=(l.imageHeight/2-v)/l.fy;
 return {camera:cam.id,side:cam.s,origin:[cam.position.x,cam.position.y,cam.position.z],direction:[cam.forward.x+h*cam.right.x,cam.forward.y+h*cam.right.y,z],angularSigma:Math.max(.5,amp/Math.sqrt(3))/Math.min(l.fx,l.fy)};
}
function packets(rows,config,amp,drop,peopleMode){
 const cams=[...pair(config,-1),...pair(config,1)];
 return rows.map((r,i)=>{
  const rayEvidence=[];
  if(r.xyz&&r.prev&&r.next&&r.people!==null){
   const people=peopleMode==='ideal'?[]:r.people;
   const p=vec(r.xyz),p0=vec(r.prev),p1=vec(r.next);
   for(let j=0;j<cams.length;j++){
    const c=cams[j];if(drop(r,j))continue;
    const o=geom(api,c,{p,p0,p1,people});
    if(!classify(o,c.lens).qualified)continue;
    const ray=project(c,o,i,j,amp);if(ray)rayEvidence.push(ray);
   }
  }
  return {t:r.t,rayEvidence};
 });
}
// Contact event supported by two separately measured local arcs. Different
// halves may use different stereo pairs; never bridge over unknown frames.
function arcs(points){
 const out=[];
 for(let k=4;k<=points.length-4;k++){
  const a=points.slice(k-4,k),b=points.slice(k,k+4);
  const ids=new Set([...a,...b].map(p=>p.sourceTrackId??'synthetic'));
  if(ids.size!==1)continue;
  const gap=b[0].t-a[3].t;if(gap<=0||gap>.055)continue;
  const mid=(b[0].t+a[3].t)/2;
  const fit=q=>{
   if(q.some((p,i)=>i&&p.t-q[i-1].t>.045))return null;
   const ts=q.map(p=>p.t-mid),mean=ts.reduce((s,x)=>s+x,0)/ts.length,den=ts.reduce((s,x)=>s+(x-mean)**2,0);
   if(den<=0)return null;
   const vals=q.map((p,i)=>p.xyz.map((x,j)=>x+(j===2?4.905*ts[i]**2:0)));
   const avg=[0,1,2].map(j=>vals.reduce((s,p)=>s+p[j],0)/vals.length);
   const v=[0,1,2].map(j=>vals.reduce((s,p,i)=>s+(ts[i]-mean)*(p[j]-avg[j]),0)/den);
   const pos=avg.map((x,j)=>x-mean*v[j]);
   const e=Math.sqrt(vals.reduce((s,p,i)=>s+norm(p,pos.map((x,j)=>x+v[j]*ts[i]))**2,0)/vals.length);
   return e<=.10?{pos,v,e}:null;
  };
  const u=fit(a),v=fit(b);if(!u||!v)continue;
  const d=u.pos.map((x,j)=>x-v.pos[j]),dv=u.v.map((x,j)=>x-v.v[j]),den=dv.reduce((s,x)=>s+x*x,0);
  if(den<9)continue;
  const tau=Math.max(a[3].t-mid,Math.min(b[0].t-mid,-d.reduce((s,x,j)=>s+x*dv[j],0)/den));
  const p=u.pos.map((x,j)=>x+u.v[j]*tau-(j===2?4.905*tau*tau:0)),q=v.pos.map((x,j)=>x+v.v[j]*tau-(j===2?4.905*tau*tau:0));
  if(norm(p,q)>.12)continue;
  const [x,y,z]=p.map((a,j)=>(a+q[j])/2);let kind=null;
  if(x<-.06||x>10.06||y<-.06||y>20.06)continue;
  if(z>=-.03&&z<=.14&&u.v[2]<-1.5&&v.v[2]>.5)kind='floor';
  else if(Math.abs(y-10)<=.16&&z>=.10&&z<=.94&&Math.abs(u.v[1])>=2&&(u.v[1]*v.v[1]<0||Math.abs(v.v[1])<=.25*Math.abs(u.v[1])))kind='net';
  else if(z>=.10&&((Math.min(x,10-x)<=.15&&u.v[0]*v.v[0]<0&&Math.abs(u.v[0])>=2)||(Math.min(y,20-y)<=.15&&u.v[1]*v.v[1]<0&&Math.abs(u.v[1])>=2)))kind='wall_or_fence';
  if(!kind||out.some(e=>e.kind===kind&&Math.abs(e.t-mid-tau)<.12))continue;
  out.push({kind,t:mid+tau,xyz:[x,y,z],preResidual:u.e,postResidual:v.e,support:[...a,...b].map(p=>p.frame),confirmed:false,source:'virtual_measured_ray_arcs'});
 }
 return out;
}
function replay(rows,c,amp,drop,peopleMode){
 const ps=packets(rows,c,amp,drop,peopleMode),fs=packetCandidates(ps),raw=fs.flatMap(f=>f.candidates.length===1?[{...f.candidates[0],t:f.t,frame:f.frame,sourceTrackId:rows[f.frame].trackId??'synthetic'}]:[]);
 const summary={frames:rows.length,sourceAvailable:rows.filter(r=>r.xyz).length,sourceWithPeople:rows.filter(r=>r.xyz&&r.people!==null).length,any:ps.filter(p=>p.rayEvidence.length>0).length,stereo:raw.length,rawContacts:arcs(raw),modes:{}};
 for(const [name,factory] of [['v2',createMHT],['rate-aware',createRateAwareMHT]]){
  const m=factory(),p=[];for(const f of fs){const q=m.step(f);if(q)p.push({...q,sourceTrackId:rows[q.frame].trackId??'synthetic'});}
  summary.modes[name]={observed:p.length,contacts:contactCandidates(p),arcContacts:arcs(p),within25cm:p.filter(q=>rows[q.frame].xyz&&norm(q.xyz,rows[q.frame].xyz)<=.25).length};
 }
 return summary;
}
function flight(kind,t){
 // Synthetic known single collision at t=.25 (or no collision for flythrough).
 const d=t-.25;
 if(kind==='floor')return [5+2*d,14+4*d,.033+(d<0?-5:3.5)*d-4.905*d*d];
 if(kind==='net')return [5+.4*d,10+(d<0?8:-2.8)*d,.65-1*d-4.905*d*d];
 if(kind==='wall_or_fence')return [9.967+(d<0?5:-3.5)*d,15+2*d,1.3+.5*d-4.905*d*d];
 return [5,10+8*d,1.35+.5*d-4.905*d*d];
}
function synthetic(kind,fps){
 const rows=[];for(let i=0;i<=Math.floor(.5*fps);i++){const t=i/fps;rows.push({t,xyz:flight(kind,t),prev:flight(kind,t-.0005),next:flight(kind,t+.0005),people:[]});}return rows;
}
function runSynthetic(){
 const output=[];
 for(const c of configs)for(const fps of testFps)for(const amp of [0,.5,1.5])for(const kind of ['floor','net','wall_or_fence','flythrough'])for(const mask of ['none','one_camera_80ms','both_80ms']){
  const rows=synthetic(kind,fps),drop=(r,j)=>Math.abs(r.t-.25)<.04&&(mask==='both_80ms'||mask==='one_camera_80ms'&&j%2===0);
  const r=replay(rows,c,amp,drop,'ideal'),e=r.rawContacts;
  output.push({config:id(c),fps,amp,kind,mask,...r,matched:e.some(q=>q.kind===kind&&Math.abs(q.t-.25)<=.045),falseEvents:e.filter(q=>q.kind!==kind||Math.abs(q.t-.25)>.045).length});
 }
 return output;
}
function sourceRows(s){
 const obs=new Map();
 for(const tr of s.tracks)for(const o of tr.observations)obs.set(o.frame,{...o,trackId:tr.id});
 if(!obs.size)return [];
 const lo=Math.min(...obs.keys()),hi=Math.max(...obs.keys());
 const positions=JSON.parse(fs.readFileSync(path.join(root,'research/padelvic-pilot/real12/positions.json')));
 const rows=[];
 for(let f=lo;f<=hi;f++){
  const q=obs.get(f),a=obs.get(f-1),b=obs.get(f+1),p=positions[f];
  const people=p&&p.length>=16&&p.slice(8,16).every(Number.isFinite)?Array.from({length:4},(_,i)=>({x:p[9+2*i]-10,y:p[8+2*i]-5,r:.25,h:1.75})):null;
  // Exposure displacement only if adjacent measured samples share identity.
  const xyz=q?.source.xyz,valid=xyz&&a&&b&&a.trackId===q.trackId&&b.trackId===q.trackId;
  rows.push({t:f/50,trackId:q?.trackId??null,xyz:xyz??null,prev:valid?xyz.map((x,j)=>x-.0005*(b.source.xyz[j]-a.source.xyz[j])/.04):null,next:valid?xyz.map((x,j)=>x+.0005*(b.source.xyz[j]-a.source.xyz[j])/.04):null,people});
 }
 return rows;
}
function runSource(inp){
 const d=JSON.parse(fs.readFileSync(inp)),out=[];
 for(const s of d.filter(x=>x.variant==='moderate')){
  const rows=sourceRows(s);
  for(const c of configs)for(const mode of ['historical_players','ideal_no_players']){
   // Ideal replay is an upper bound; unknown player position is not observed.
   const rr=mode==='ideal_no_players'?rows.map(r=>({...r,people:[]})):rows;
   out.push({clip:s.id,config:id(c),mode,...replay(rr,c,.5,()=>false,mode==='ideal_no_players'?'ideal':'historical')});
  }
 }
 return out;
}
function main(inp,out){
 const synthetic=runSynthetic(),source=runSource(inp),report={synthetic,source,fullMatchPass:false,limitations:['Virtual rays from synthetic or source-selected 3D hypotheses, no rendered pixels or virtual YOLO.','Historical player coordinates may be interpolated; ideal mode is a separate upper bound.','No rays from source gaps or unobserved predictions.','Virtual contacts are not independent real physical witnesses.']};
 fs.writeFileSync(out,JSON.stringify(report));const groups={};
 for(const r of synthetic){const k=[r.config,r.fps,r.amp,r.mask].join('|'),q=groups[k]??={matched:0,expected:0,falseEvents:0,stereo:0,frames:0};q.expected+=+(r.kind!=='flythrough');q.matched+=+r.matched;q.falseEvents+=r.falseEvents;q.stereo+=r.stereo;q.frames+=r.frames;}
 console.log('VIRTUAL_FOUR '+JSON.stringify({groups,source:source.map(r=>({...r,rawContacts:r.rawContacts.length,modes:Object.fromEntries(Object.entries(r.modes).map(([k,v])=>[k,{...v,contacts:v.contacts.length,arcContacts:v.arcContacts.length}]))}))}));
}
module.exports={arcs,flight,synthetic,replay,runSynthetic,packets,sourceRows,configs,originalConfig,testFps};
if(require.main===module)main(...process.argv.slice(2));
