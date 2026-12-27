'use strict';
// Input firewall for the file and live adapters. The recording supplies
// sensor measurements only, never labels, attempts, side maps or awards.
const {createLiveRuntime}=require('./live-runtime');
const {valid}=require('../vision/ray-flight');
const {camerasForMount}=require('../vision/observability');

function fields(x,keys){
  if(!x||typeof x!=='object'||Array.isArray(x)||Object.keys(x).some(k=>!keys.includes(k)))
    throw Error('Unexpected fields in optical stream');
}
function createOpticalSession(header,{integratedRecovery=true,extendedRecovery=true}={}){
  fields(header,['schema','matchId','clockId','fps','mountSide','firstServerSide','start','setsToWin','format','nearTeam']);
  const {schema,matchId,clockId,fps,mountSide,firstServerSide,start,setsToWin=2,format='advantage',
         nearTeam=firstServerSide===-1?0:1}=header;
  if(schema!=='swoosh-rays-v1'||![matchId,clockId].every(s=>typeof s==='string'&&s.trim())||
     ![1,-1].includes(mountSide)||![1,-1].includes(firstServerSide)||![0,1].includes(nearTeam)||
     !Number.isFinite(fps)||fps<20||fps>240||!Number.isFinite(start)||start<0)
    throw Error('Invalid recording setup');
  const rig=camerasForMount(mountSide);
  const runtime=createLiveRuntime({automaticScore:true,userGameStartRequired:true,mountSide,
    integratedRecovery,extendedRecovery,doubleBounceScore:true,robustBounce:true,graphPeriod:1,graphPaths:1,
    estimatedScoreConfig:{started:false,autoChangeEnds:true,rule:format,setsToWin}});
  runtime.startGame({id:'start',t:start,readyAt:start,firstServerSide,nearTeam});
  let frames=0,first=null,last=null,observed=0;
  // Cover the entire active motion window without retaining a match worth
  // of camera IDs. Commit IDs only once the entire packet has passed.
  const recent=new Map(), batches=[];
  function push(f){
    fields(f,['t','readyAt','candidates','players']);
    if(!Number.isFinite(f.t)||f.t<0||!Number.isFinite(f.readyAt)||f.readyAt<f.t||
       !Array.isArray(f.candidates)||f.candidates.length>8)throw Error('Invalid optical frame');
    if(!frames&&f.t>start+1/fps+1e-6)throw Error('Recording begins after START');
    if(last!==null&&Math.abs((f.t-last)*fps-1)>.2)throw Error('Discontinuous frame clock at '+f.t);
    const ids=new Set();
    for(const r of f.candidates){
      fields(r,['camera','side','origin','direction','angularSigma','observationId','provenance','readyAt']);
      const c=rig.find(c=>c.id===r.camera);
      if(!valid(r)||!c||c.side!==r.side||c.o.some((v,i)=>Math.abs(v-r.origin[i])>1e-6)||
         r.provenance!=='input_ray'||typeof r.observationId!=='string'||!r.observationId.trim()||
         (ids.has(r.observationId)||recent.get(r.observationId)>=f.t-3)||!Number.isFinite(r.readyAt)||r.readyAt<f.t||r.readyAt>f.readyAt)
        throw Error('Invalid or unavailable camera observation at '+f.t);
      const length=Math.hypot(...r.direction);
      const forward=r.direction.reduce((sum,x,i)=>sum+x*c.f[i],0);
      if(!Number.isFinite(length)||!(forward>0)||!Number.isFinite(forward))
        throw Error('Invalid bearing at '+f.t);
      ids.add(r.observationId);
    }
    if(f.players!=null){
      const p=f.players;
      fields(p,['t','readyAt','players']);
      if(!Number.isFinite(p.t)||!Number.isFinite(p.readyAt)||p.t>f.t||p.readyAt<p.t||
         p.readyAt>f.readyAt||!Array.isArray(p.players)||p.players.length>4)throw Error('Invalid player sample');
      for(const q of p.players){
        fields(q,['xy','side','appearance','observed']);
        if(!Array.isArray(q.xy)||q.xy.length!==2||!q.xy.every(Number.isFinite)||
           q.xy[0]<0||q.xy[0]>10||q.xy[1]<0||q.xy[1]>20||![-1,1].includes(q.side)||
           Math.sign(q.xy[1]-10)!==q.side||typeof q.observed!=='boolean'||
           q.appearance!=null&&(!Array.isArray(q.appearance)||q.appearance.length>2048||!q.appearance.every(Number.isFinite)))
          throw Error('Invalid player observation');
      }
    }
    const update=runtime.push(f);
    while(batches.length&&batches[0].t<f.t-3){
      for(const id of batches.shift().ids)recent.delete(id);
    }
    if(ids.size)batches.push({t:f.t,ids});
    for(const id of ids)recent.set(id,f.t);
    first??=f.t;last=f.t;frames++;if(update.tracking!=='await_user_start'&&f.candidates.length)observed++;
    return update;
  }
  function snapshot(){
    const board=runtime.display().estimatedScore;
    return {matchId,clockId,frames,first,last,observed,channel:'video_estimate',scoreEligible:false,
      coordinateSystem:'stable-team',rules:{format,setsToWin},complete:false,
      provisionalFinished:board.status==='finished'&&!board.pendingIds.length,
      points:board.pointResults,board};
  }
  function finish(){
    if(!observed)throw Error('No camera observations after START');
    const result=snapshot(),audit=runtime.report();
    return {...result,tracking:{recovery:audit.pipeline.recovery,selected:audit.metrics.selected,
      monoSelected:audit.metrics.monoSelected,segmentation:audit.segmentation.counts,
      flow:audit.automaticScore.counts},exchanges:audit.pipeline.rallyStarts,sideChanges:runtime.estimatedJournal().filter(e=>e.kind==='side_map'),
      reviews:audit.automaticScore.reviews,fit:audit.measuredFloor?.counts,verifiedPoints:audit.verifiedPoints};
  }
  return {push,snapshot,finish};
}
module.exports={createOpticalSession};
