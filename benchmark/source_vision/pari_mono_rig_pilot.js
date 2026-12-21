'use strict';
// Research-only bridge: monocular 2D candidate observations -> gravity-constrained
// 3D hypotheses -> nominal one-sided SWOOSH rays. Never independent sensor truth.
// Inputs contain only pixels; no score/reference files are opened here.
const fs=require('node:fs'),path=require('node:path');
const {optics,projectFrame}=require('./optical_recovery_full');
const {createLiveRuntime}=require('../../engine/integration/live-runtime');
const {createPlayerIdentity}=require('../../engine/vision/player-identity');
const {createSensor}=require('./rig_sensor');
const F=355.2674532740699,C=[5.01490787,-.09321346,4.3105978];
const R=[[.9987601502,-.0497588957,.0014881761],[-.0322579721,-.6696719844,-.7419561015],[.0379155061,.7409881818,-.6704468128]];
const dot=(a,b)=>a.reduce((s,x,j)=>s+x*b[j],0);
const norm=a=>Math.hypot(...a),sub=(a,b)=>a.map((x,j)=>x-b[j]);
const rt=a=>[0,1,2].map(j=>R.reduce((s,r,k)=>s+r[j]*a[k],0));
const G=R.map(r=>-9.81*r[2]);
const geometry={sourceImage:[960,540],focal:F,center:C,rotation:R,manualLandmarkRmsPx:4.794,sourceModel:'approximate pinhole fit from visible service lines, net top, and far floor corners; unvalidated',mountSide:1,baseline:.12,height:.76,yaw:25,hfov:110,vfov:90};
function solve(rows,force=null){
 const n=6,A=Array.from({length:n},()=>Array(n+1).fill(0));
 for(const [a,b] of rows){
  for(let i=0;i<n;i++){for(let j=0;j<n;j++)A[i][j]+=a[i]*a[j];A[i][n]+=a[i]*b;}
 }
 if(force!==null){A[2][2]+=1e6;A[2][n]+=force*1e6;}
 for(let i=0;i<n;i++){
  let k=i;for(let j=i+1;j<n;j++)if(Math.abs(A[j][i])>Math.abs(A[k][i]))k=j;
  [A[k],A[i]]=[A[i],A[k]];
  const v=A[i][i];if(Math.abs(v)<1e-10)return null;
  for(let j=i;j<=n;j++)A[i][j]/=v;
  for(let l=0;l<n;l++)if(l!==i){const d=A[l][i];for(let j=i;j<=n;j++)A[l][j]-=d*A[i][j];}
 }
 const q=A.map(a=>a[n]);return q.every(Number.isFinite)?q:null;
}
function fit(q,force=null){
 const center=(q[0].t+q.at(-1).t)/2,scale=(q.at(-1).t-q[0].t)/2;
 const equations=[];for(let i=0;i<q.length;i++)if(i%4!==2){
  const p=q[i],d=p.t-center,s=d/scale,u=(p.x-480)/F,v=(p.y-270)/F,g=G.map(x=>.5*x*d*d);
  equations.push([[1,0,-u,s,0,-u*s],u*g[2]-g[0]],[[0,1,-v,0,s,-v*s],v*g[2]-g[1]]);
 }
 const x=solve(equations,force);if(!x)return null;
 const points=[],train=[],test=[];
 for(let i=0;i<q.length;i++){
  const p=q[i],d=p.t-center,s=d/scale,pc=[0,1,2].map(j=>x[j]+x[j+3]*s+.5*G[j]*d*d);
  if(pc[2]<.3)return null;
  const xyz=rt(pc).map((v,j)=>v+C[j]),velocity=rt([0,1,2].map(j=>x[j+3]/scale+G[j]*d));
  if(xyz[0]<-.05||xyz[0]>10.05||xyz[1]<-.05||xyz[1]>20.05||xyz[2]<.02||xyz[2]>7||norm(velocity)>45)return null;
  const e=Math.hypot(480+F*pc[0]/pc[2]-p.x,270+F*pc[1]/pc[2]-p.y);
  (i%4===2?test:train).push(e);points.push({t:p.t,xyz,frame:p.frame});
 }
 const rms=a=>Math.sqrt(a.reduce((s,e)=>s+e*e,0)/a.length);
 if(norm(sub(points[0].xyz,points.at(-1).xyz))/(2*scale)<2)return null;
 return {points,depth:x[2],train:rms(train),heldOut:rms(test),maxHeldOut:Math.max(...test),readyAt:q.at(-1).t+.05};
}
// Greedy, one-to-one image-track proposals; these are not verified ball IDs.
function tracks(rows){
 let active=[],finished=[],next=0;
 for(let i=0;i<rows.length;i++){
  const [t,, ,bs]=rows[i];const cand=bs.filter(b=>b[3]<=126&&b[4]>=45&&b[2]<=140&&b[0]>=0&&b[0]<960&&b[1]>=0&&b[1]<540&&!(b[0]<960*.301&&b[1]<540*.235)).map(b=>({t,frame:i,x:b[0],y:b[1],u:b[3]}));
  const recent=[];for(const tr of active){if(t-tr.p.at(-1).t<=.101)recent.push(tr);else if(tr.p.length>=12)finished.push(tr);}active=recent;
  const pairs=[];for(let a=0;a<active.length;a++){
   const tr=active[a],last=tr.p.at(-1),d=t-last.t;if(d<.015)continue;
   const prev=tr.p.at(-2),vx=prev?(last.x-prev.x)/(last.t-prev.t):0,vy=prev?(last.y-prev.y)/(last.t-prev.t):0;
   for(let b=0;b<cand.length;b++){const p=cand[b],e=Math.hypot(p.x-last.x-vx*d,p.y-last.y-vy*d),travel=Math.hypot(p.x-last.x,p.y-last.y);
    if(travel<=1500*d+3&&e<=(prev?7+travel*.35:42)&&Math.abs(p.u-last.u)<=16)pairs.push({a,b,cost:e+Math.abs(p.u-last.u)*.35+6*d/.033});
   }
  }
  pairs.sort((a,b)=>a.cost-b.cost);const aa=new Set(),bb=new Set();
  for(const z of pairs)if(!aa.has(z.a)&&!bb.has(z.b)){active[z.a].p.push(cand[z.b]);aa.add(z.a);bb.add(z.b);}
  cand.forEach((p,j)=>{if(!bb.has(j))active.push({id:next++,p:[p]});});
 }
 return finished.concat(active.filter(tr=>tr.p.length>=12));
}
function analyze(file,playout=.5,{integratedRecovery=false,onTrace=null,sensorRig=false}={}){
 if(![.5,.9].includes(playout))throw Error('playout must be .5 (live) or .9 (legacy diagnostic)');
 const d=JSON.parse(fs.readFileSync(file));if(d.schema!=='court-pixels-v1'||d.featureWidth!==960)throw Error('wrong source schema');
 const ts=tracks(d.rows),fits=[],stats={frames:d.rows.length,rawTrackProposals:ts.length,windows:0,physicallyPlausible:0,heldOutPass:0,ambiguousDepth:0,acceptedFits:0,ambiguousFrames:0,sourceHypothesisFrames:0,rayFrames:0,monoFrames:0,stereoFrames:0};
 for(const tr of ts)for(let k=0;k+12<=tr.p.length;k+=6){
  const w=tr.p.slice(k,k+18);if(w.length<12||w.at(-1).t-w[0].t<.35||w.at(-1).t-w[0].t>.8||w.some((p,i)=>i&&p.t-w[i-1].t>.071))continue;
  if(Math.hypot(w.at(-1).x-w[0].x,w.at(-1).y-w[0].y)<18)continue;
  stats.windows++;const a=fit(w);if(!a)continue;stats.physicallyPlausible++;
  if(a.train>2.5||a.heldOut>3||a.maxHeldOut>5)continue;stats.heldOutPass++;
  const alt=[.75,1.25].map(s=>fit(w,a.depth*s));
  if(alt.some(b=>b&&b.train<=a.train+2&&b.heldOut<=a.heldOut+2)){stats.ambiguousDepth++;continue;}
  stats.acceptedFits++;fits.push({...a,track:tr.id});
 }
 const byFrame=new Map();
 for(const a of fits)for(const p of a.points){const f=byFrame.get(p.frame)??[];f.push({...p,track:a.track,readyAt:a.readyAt,quality:a.heldOut});byFrame.set(p.frame,f);}
 const api=optics(),cs=api.makeSwoosh14(.12,25).map(c=>({...c,position:api.V(.015+(c.s===1?.06:0),c.position.y,c.position.z)}));
 const ids={'П1':'1:0','П2':'1:1','Л1':'-1:0','Л2':'-1:1'};
 if(api.W!==1280||api.H!==800||cs.length!==4)throw Error('wrong rig');
 const sensor=sensorRig?createSensor({playout}):null;
 let sourceTrace=null;
 const runtime=createLiveRuntime({graphPeriod:.5,graphPaths:2,integratedRecovery,onTrace:onTrace?q=>onTrace({...sourceTrace,...q}):null,netMotionProposal:integratedRecovery,automaticScore:true,monoNetDrop:true,doubleBounceScore:true,mixedBounceScore:true,estimatedScoreConfig:{started:false,nearTeam:null}});
 const evidence=[],events=[],sourceReasons={},sensorLosses={};
 const identity=createPlayerIdentity(),playerSamples=d.players??[];
 if(!Array.isArray(playerSamples)||playerSamples.some((p,i)=>!Number.isFinite(p.t)||!Number.isFinite(p.readyAt)||p.readyAt<p.t||i&&p.t<=playerSamples[i-1].t))throw Error('invalid source player clock');
 let playerIndex=0,people=null;
 for(let i=0;i<d.rows.length;i++){
  const t=d.rows[i][0],watermark=t+playout,opts=(byFrame.get(i)??[]).filter(p=>p.readyAt<=watermark);
  while(playerIndex<playerSamples.length&&playerSamples[playerIndex].t<=t&&playerSamples[playerIndex].readyAt<=watermark){
   const sample=playerSamples[playerIndex++],linked=identity.step(sample);
   // Anonymous conditional identity from the external camera only.
   // Do not turn formation into a verified start or actual team map.
   const ps=sample.players.map(p=>{const q=linked.players?.find(q=>q.xy[0]===p.xy[0]&&q.xy[1]===p.xy[1]);return q?{...p,id:q.id,trackletId:q.id,team:q.team}:p;});
   people={...sample,players:ps,valid:sample.valid===true,source:'external_camera_player_proposals'};
  }
  const context=people&&t-people.t<=.65?people:null;
  let rays=[],sourceHypothesis=null,sourceReason='no_accepted_fit',projectionReasons={};
  const allOpts=byFrame.get(i)??[];if(allOpts.length&&!opts.length)sourceReason='fit_not_ready';
  if(opts.length){
   // Competing pixel tracks / disjoint depth fits are NOT resolved by picking
   // the one that best explains a point. Only mutually close same-track fits.
   if(new Set(opts.map(p=>p.track)).size>1||opts.some(p=>norm(sub(p.xyz,opts[0].xyz))>.35)){stats.ambiguousFrames++;sourceReason='competing_source_hypotheses';}
   else{
    opts.sort((a,b)=>a.quality-b.quality);const p=opts[0];sourceHypothesis=p;stats.sourceHypothesisFrames++;
    if(!sensor){const q=projectFrame(api,cs,p.xyz,context,t);
    rays=q.qualified.map(r=>({...r,camera:ids[r.camera],observationId:'pari:'+i+'/'+ids[r.camera],readyAt:p.readyAt}));
    sourceReason=rays.length?'projected':'optically_rejected';projectionReasons=q.reason;
    stats.rayFrames+=+(rays.length>0);stats.monoFrames+=+(rays.length===1);stats.stereoFrames+=+(rays.length===2);
    if(rays.length)evidence.push({frame:i,t,xyz:p.xyz,sourceTrack:p.track,fitReadyAt:p.readyAt,rayCount:rays.length});}
   }
  }
  let inputFrame={t,readyAt:watermark,candidates:rays,players:context};
  if(sensor){
   const q=sensor.step({t,tick:i,xyz:sourceHypothesis?.xyz??null,sourceReadyAt:sourceHypothesis?.readyAt??t,peopleXY:context?.players.map(p=>p.xy)??null,peopleTime:context?.t??t});
   inputFrame=q.frame;rays=q.frame.candidates;projectionReasons=Object.fromEntries(Object.entries(q.diagnostics).map(([k,v])=>[k,v.reason]));
   for(const reason of Object.values(projectionReasons))sensorLosses[reason]=(sensorLosses[reason]??0)+1;
   if(sourceHypothesis){sourceReason=rays.length?'projected':'optically_rejected';stats.rayFrames+=+(rays.length>0);stats.monoFrames+=+(rays.length===1);stats.stereoFrames+=+(rays.length===2);if(rays.length)evidence.push({frame:i,t,xyz:sourceHypothesis.xyz,sourceTrack:sourceHypothesis.track,fitReadyAt:sourceHypothesis.readyAt,rayCount:rays.length});}
  }
  sourceReasons[sourceReason]=(sourceReasons[sourceReason]??0)+1;
  sourceTrace={frame:i,pixelCandidates:d.rows[i][3].length,fitHypotheses:allOpts.length,readyHypotheses:opts.length,sourceReason,projectionReasons,sourcePlayerCount:context?.players?.length??0};
  const q=runtime.push(inputFrame);
  if(q.autoEstimate)events.push(q.autoEstimate);
 }
 const report=runtime.report();
 return {start:d.start,end:d.end,playoutSeconds:playout,stats,sourceReasons,sensorRig,sensorLosses,sourcePlayerIdentity:identity.report(),metrics:report.metrics,pipeline:report.pipeline,events,automaticScore:report.automaticScore.counts,display:report.display,verifiedPoints:report.verifiedPoints,officialScore:report.officialScore,evidence};
}
if(require.main===module){
 const [out,...inputs]=process.argv.slice(2),results=[],playout=Number(process.env.PARI_PLAYOUT_SECONDS??.5),integratedRecovery=process.env.PARI_RECOVERY==='1',sensorRig=process.env.PARI_SENSOR_RIG==='1';
 const traces=[];
 for(const file of inputs){const r=analyze(file,playout,{integratedRecovery,sensorRig,onTrace:process.env.PARI_TRACE==='1'?q=>traces.push(JSON.stringify({clip:path.basename(file),...q})):null});results.push({file:path.basename(file),...r});console.log(JSON.stringify({file:path.basename(file),stats:r.stats,metrics:r.metrics,score:r.officialScore,automatic:r.automaticScore}));}
 fs.writeFileSync(out,JSON.stringify({mode:'conditional_monocular_reconstruction_to_virtual_rays_pilot',geometry,playoutSeconds:playout,integratedRecovery,sensorRig,results,fullMatchPass:false,limitations:['Approximate manually calibrated single source view, depth tests are heuristic, no independent 3D ball truth.','Input track candidates not validated as ball; no inference on unprocessed portions.','Optional external-camera player proposals are unverified and only recent positions affect projection; missing coverage remains unknown. No-player runs are optimistic.','Retrospective fits retain actual fit-completion availability; .5s playout matches runtime lag. .9s is legacy rejection diagnostic only. No physical sensor images.','No score labels or audio used for inference, team map and match start unknown.','Never interpret conditional virtual observations as independently observed hardware evidence.']},null,2));
 if(traces.length)fs.writeFileSync(out+'.trace.jsonl.gz',require('node:zlib').gzipSync(traces.join('\n')+'\n'));
}
module.exports={fit,tracks,analyze,geometry};
