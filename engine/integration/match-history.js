'use strict';
// A recording-wide observation ledger, not proof of continuous ball visibility.
// Every source frame is registered, even if the virtual cameras see nothing.
// Tracking output is joined by frame number; late revisions remain separate.
function createMatchHistory(){
 const frames=[],byTime=new Map(),windows=[],revisions=[],revisionIds=new Set(),finite=Number.isFinite;
 let previous=-Infinity;
 function observe(f){
  if(!f||f.frame!==frames.length||!finite(f.t)||f.t<0||f.t<=previous||!finite(f.readyAt)||f.readyAt<f.t||typeof f.sourcePresent!=='boolean'||!Array.isArray(f.candidates))throw Error('invalid history frame');
  const ids=f.candidates.map(r=>r.observationId);
  if(ids.some(id=>typeof id!=='string'||!id)||new Set(ids).size!==ids.length)throw Error('invalid history observations');
  const cameras=f.candidates.map(r=>r.camera);
  if(cameras.some(c=>typeof c!=='string'||!c)||new Set(cameras).size!==cameras.length||cameras.length>4)throw Error('invalid history cameras');
  const row={frame:f.frame,t:f.t,readyAt:f.readyAt,sourcePresent:f.sourcePresent,cameras,observationIds:ids,tracking:'not_processed',window:null,selectedIds:[],trackId:null,alternatives:[],scoreEligible:false};
  byTime.set(f.t,row);frames.push(row);previous=f.t;
 }
 function trackWindow({id,rows,asOf,revisions:late=[]}){
  if(id!==windows.length||!finite(asOf)||!Array.isArray(rows)||!rows.length||!Array.isArray(late))throw Error('invalid tracking window');
  const ids=new Set(),staged=[];
  let last=-Infinity;
  for(const r of rows){
   const f=byTime.get(r.t),selected=r.selected?.observationIds??[];
   if(!f||r.t<=last||f.window!==null||asOf<f.readyAt||typeof r.status!=='string'||!Array.isArray(selected)||selected.some(x=>!f.observationIds.includes(x))||new Set(selected).size!==selected.length||r.confirmed===true||r.scoreEligible===true)throw Error('invalid tracking history row');
   last=r.t;ids.add(r.t);staged.push([f,r.status,selected.slice(),r.selected?.trackId??null,(r.alternatives??[]).map(a=>({trackId:a.trackId,xyz:a.xyz?.slice(),sigma:a.sigma,mode:a.mode,event:a.event??null,...(a.impactHistory?.length?{impactHistory:JSON.parse(JSON.stringify(a.impactHistory))}:{}),...(a.spinMode?{spinMode:a.spinMode}:{}),...(a.outside?{outside:true}:{}),observationIds:a.observationIds?.slice()??[],confirmed:false,identityCertified:false,scoreEligible:false})),r.readyAt??asOf]);
  }
  const pending=[];
  for(const r of late){
   const f=byTime.get(r.t);
   if(!f||(!ids.has(r.t)&&f.window===null)||!finite(r.readyAt)||r.readyAt<f.readyAt||r.readyAt>asOf||!Array.isArray(r.observationIds)||!r.observationIds.length||r.observationIds.some(x=>!f.observationIds.includes(x))||new Set(r.observationIds).size!==r.observationIds.length||r.newMeasurement!==false||r.scoreEligible!==false||r.confirmed!==false)throw Error('invalid history revision');
   const key=JSON.stringify([r.t,r.readyAt,r.observationIds.slice().sort()]);
   if(!revisionIds.has(key)&&!pending.some(q=>q.key===key))pending.push({key,frame:f.frame,t:r.t,readyAt:r.readyAt,observationIds:r.observationIds.slice(),newMeasurement:false,confirmed:false,scoreEligible:false});
  }
  for(const [f,status,selected,trackId,alternatives,readyAt] of staged){f.window=id;f.tracking=status;f.selectedIds=selected;f.trackId=trackId;f.alternatives=alternatives;f.trackingReadyAt=readyAt;}
  for(const {key,...r} of pending){revisionIds.add(key);revisions.push(r);}
  windows.push({id,start:rows[0].t,end:rows.at(-1).t,asOf,frames:rows.length});
 }
 function report({expectedFrames,expectedDuration=null}={}){
  if(!Number.isInteger(expectedFrames)||expectedFrames<1||frames.length!==expectedFrames)throw Error('incomplete recording history');
  if(expectedDuration!==null&&(!finite(expectedDuration)||expectedDuration<frames.at(-1).t))throw Error('invalid recording duration');
  const counts={noSource:0,noVirtualRay:0,mono:0,twoOrMore:0,notProcessed:0,selected:0},blindRuns=[];
  let gap=null;
  for(const f of frames){
   if(!f.sourcePresent)counts.noSource++;
   if(f.cameras.length===0){counts.noVirtualRay++;if(!gap)gap={firstFrame:f.frame,lastFrame:f.frame,start:f.t,end:f.t,frames:0};gap.lastFrame=f.frame;gap.end=f.t;gap.frames++;}
   else{if(gap){gap.nextObservedAt=f.t;blindRuns.push(gap);gap=null;}if(f.cameras.length===1)counts.mono++;else counts.twoOrMore++;}
   if(f.window===null)counts.notProcessed++;
   if(f.selectedIds.length)counts.selected++;
  }
  if(gap)blindRuns.push(gap);
  const maxBlindRunFrames=blindRuns.reduce((m,r)=>Math.max(m,r.frames),0);
  return {schemaVersion:1,summary:{frames:frames.length,start:frames[0].t,end:frames.at(-1).t,expectedDuration,recordingIndexed:true,ballCoverageComplete:false,scoreEligible:false,windows:windows.length,revisions:revisions.length,blindRuns:blindRuns.length,maxBlindRunFrames,...counts},blindRuns,windows:windows.map(w=>({...w})),revisions:revisions.map(r=>({...r,observationIds:r.observationIds.slice()}))};
 }
 function* records(){for(const f of frames)yield {...f,cameras:f.cameras.slice(),observationIds:f.observationIds.slice(),selectedIds:f.selectedIds.slice(),alternatives:JSON.parse(JSON.stringify(f.alternatives))};}
 return {observe,trackWindow,report,records};
}
module.exports={createMatchHistory};
