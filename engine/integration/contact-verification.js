'use strict';
// Local verification from original measured stereo pairs. Never use virtual
// reprojected rays, model-only points or reference winners as new evidence.
const finite=Number.isFinite,vec=(a,n)=>Array.isArray(a)&&a.length===n&&a.every(finite);
const R=.0325,G=9.81,eps=1e-8, norm=a=>Math.hypot(...a);
const side=y=>y<10?-1:1;
const raw=p=>p&&p.source==='two_source_rays'&&vec(p.xyz,3)&&vec(p.a,2)&&vec(p.b,2)&&Number.isInteger(p.frame)&&p.frame>=0&&Number.isInteger(p.gopro_frame)&&p.gopro_frame>=0&&finite(p.sep)&&p.sep>=0&&p.sep<=.06&&finite(p.clockResidual)&&Math.abs(p.clockResidual)<=.008&&finite(p.angle)&&p.angle>=.05;
const proof=p=>['panasonic:'+p.frame+':'+p.a.join(','),'gopro:'+p.gopro_frame+':'+p.b.join(',')];
const unique=a=>[...new Set(a)];
function fitArc(rows,tc){
 // Fit x,y and gravity-corrected z to measured points. No impact constraint.
 const ts=rows.map(q=>q.t-tc),mean=ts.reduce((a,b)=>a+b,0)/ts.length,den=ts.reduce((a,t)=>a+(t-mean)**2,0);
 if(den<1e-8)return null;
 const coef=[0,1,2].map(j=>{
  const y=rows.map((q,i)=>q.p.xyz[j]+(j===2?.5*G*ts[i]**2:0)),m=y.reduce((a,b)=>a+b,0)/y.length,v=y.reduce((a,b,i)=>a+(ts[i]-mean)*(b-m),0)/den;
  return [m-v*mean,v];
 });
 const xyz=coef.map(c=>c[0]),v=coef.map(c=>c[1]);
 const error=Math.max(...rows.map((q,i)=>norm(q.p.xyz.map((x,j)=>x-(xyz[j]+v[j]*ts[i]-(j===2?.5*G*ts[i]**2:0))))));
 return {xyz,v,error,den};
}
// Explicit independent certificate interface. The full neural archive has none
// of these certificates. A selected MHT track ID or a virtual projection is
// insufficient. A real producer must validate the certificates against pixels.
function identity(rows){
 const ids=new Set(rows.map(q=>q.identity?.ballId));
 if(ids.size!==1||typeof [...ids][0]!=='string'||![...ids][0]||rows.some(q=>q.identity?.observed!==true||q.identity?.ambiguous!==false||q.identity?.source!=='independent_ball_association'||typeof q.identity?.proof!=='string'||!q.identity.proof))return null;
 return {ballId:[...ids][0],proof:unique(rows.map(q=>q.identity.proof))};
}
function calibration(rows){
 return rows.every(q=>q.calibration?.certified===true&&typeof q.calibration?.proof==='string'&&q.calibration.proof&&finite(q.calibration?.positionErrorBound)&&q.calibration.positionErrorBound>0&&q.calibration.positionErrorBound<=.025&&finite(q.calibration?.clockErrorBound)&&q.calibration.clockErrorBound>=0&&q.calibration.clockErrorBound<=.002);
}
function assessContact(rows,{netHeight=.88}={}){
 if(!Array.isArray(rows)||rows.length!==7||rows.some(q=>!finite(q?.t)||!finite(q.readyAt)||q.readyAt<q.t||!raw(q.p)))return {status:'review',reason:'missing_original_stereo_support'};
 if(rows.some((q,i)=>i&&(q.t<=rows[i-1].t||q.t-rows[i-1].t>.045+eps||q.p.frame<=rows[i-1].p.frame||q.p.gopro_frame<=rows[i-1].p.gopro_frame)))return {status:'review',reason:'gap_or_reused_frame'};
 const mid=rows[3],a=fitArc(rows.slice(0,3),mid.t),b=fitArc(rows.slice(4),mid.t);
 if(!a||!b||Math.max(a.error,b.error)>.035||norm(a.v)>45||norm(b.v)>45||norm(a.xyz.map((x,i)=>x-b.xyz[i]))>.09||[a,b].some(q=>norm(q.xyz.map((x,i)=>x-mid.p.xyz[i]))>.09))return {status:'review',reason:'inconsistent_measured_arcs'};
 const p=mid.p.xyz,cert=calibration(rows),id=identity(rows);
 // Fit consistency is not a calibrated measurement error. In verified mode
 // propagate the externally supplied bound into slopes and impact location.
 const E=cert?Math.max(...rows.map(q=>q.calibration.positionErrorBound+45*q.calibration.clockErrorBound)):.025;
 const velErr=arc=>E*Math.sqrt(3/arc.den);
 const ea=velErr(a),eb=velErr(b);
 const margin=Math.max(.06,3*E);
 const inside=p[0]>margin&&p[0]<10-margin&&p[1]>margin&&p[1]<20-margin;
 const candidates=[];
 const floor=p[2]>=-E&&Math.abs(p[2]-R)<=Math.max(.06,E)&&inside&&Math.abs(p[1]-10)>margin&&a.v[2]+ea<-1&&b.v[2]-eb>.5;
 if(floor)candidates.push('ground');
 const net=inside&&Math.abs(Math.abs(p[1]-10)-R)<=Math.max(.06,E)&&p[2]>margin&&p[2]<netHeight-margin&&Math.sign(a.v[1])===-Math.sign(p[1]-10)&&Math.sign(b.v[1])===Math.sign(p[1]-10)&&Math.abs(a.v[1])>2+ea&&Math.abs(b.v[1])>.5+eb;
 if(net)candidates.push('net_ball');
 // Only unambiguous end glass interior. Side glass/fence and corners need
 // surveyed surface topology; do not infer them from a generic wall plane.
 const endDistance=Math.min(Math.abs(p[1]-R),Math.abs(p[1]-(20-R))),inward=p[1]<10?1:-1;
 if(endDistance<=Math.max(.06,E)&&p[0]>margin&&p[0]<10-margin&&p[2]>margin&&p[2]<3-margin&&inward*a.v[1]+ea<-2&&inward*b.v[1]-eb>.5)candidates.push('wall');
 if(candidates.length!==1)return {status:'review',reason:candidates.length?'ambiguous_surface':'no_unique_physical_contact'};
 const kind=candidates[0],provenance=unique(rows.flatMap(q=>proof(q.p)));
 const evidence={kind,t:mid.t,readyAt:Math.max(...rows.map(q=>q.readyAt)),xyz:p.slice(),side:side(p[1]),source:'original_stereo_arc_check',proof:provenance,confirmed:false,identityCertified:!!id,calibrationCertified:cert,preVelocity:a.v,postVelocity:b.v,fitError:Math.max(a.error,b.error)};
 // Automatic geometric verification is conditional on independently verified
 // calibration, same-ball association and a surveyed court surface. No
 // certificate is manufactured by this module.
 const surface=rows.every(q=>q.surface?.certified===true&&q.surface.kind===kind&&typeof q.surface.proof==='string'&&q.surface.proof);
 if(!cert||!id||!surface)return {status:'supported_unverified',reason:!cert?'calibration_uncertified':!id?'identity_unresolved':'surface_unsurveyed',evidence};
 return {status:'verified',evidence:{...evidence,id:'contact:'+kind+':'+mid.p.frame,kind:'contact',contactKind:kind,source:'independent_verified_sensor',ballId:id.ballId,confirmed:true,proof:unique([...provenance,...id.proof,...rows.flatMap(q=>[q.calibration.proof,q.surface.proof])])}};
}
// Independent racket candidate extraction from measured source arcs. A
// velocity discontinuity away from court surfaces is not itself a racket hit.
function assessRacketImpulse(rows,{racketObservations=[]}={}){
 const fail=reason=>({status:'review',reason});
 if(!Array.isArray(rows)||rows.length!==7||rows.some(q=>!finite(q?.t)||!finite(q.readyAt)||q.readyAt<q.t||!raw(q.p)))return fail('missing_original_stereo_support');
 if(rows.some((q,i)=>i&&(q.t<=rows[i-1].t||q.t-rows[i-1].t>.045+eps||q.p.frame<=rows[i-1].p.frame||q.p.gopro_frame<=rows[i-1].p.gopro_frame)))return fail('gap_or_reused_frame');
 const mid=rows[3],a=fitArc(rows.slice(0,3),mid.t),b=fitArc(rows.slice(4),mid.t),p=mid.p.xyz;
 if(!a||!b||Math.max(a.error,b.error)>.035||norm(a.v)>45||norm(b.v)>45||norm(a.xyz.map((x,i)=>x-b.xyz[i]))>.09||[a,b].some(q=>norm(q.xyz.map((x,i)=>x-p[i]))>.09))return fail('inconsistent_measured_arcs');
 // Reject surface ambiguity, including near-net volleys (separate detector needed).
 if(p[2]<.3||p[2]>3.5||Math.min(p[0],10-p[0],p[1],20-p[1],Math.abs(p[1]-10))<.5)return fail('surface_or_net_ambiguity');
 const cert=calibration(rows),id=identity(rows);
 const E=cert?Math.max(...rows.map(q=>q.calibration.positionErrorBound+45*q.calibration.clockErrorBound)):.025;
 const dv=norm(a.v.map((x,i)=>x-b.v[i])),velocityError=E*(Math.sqrt(3/a.den)+Math.sqrt(3/b.den));
 if(dv-velocityError<8)return fail('impulse_below_uncertainty_bound');
 const evidence={kind:'racket_impulse_candidate',t:mid.t,readyAt:Math.max(...rows.map(q=>q.readyAt)),xyz:p.slice(),side:side(p[1]),source:'original_stereo_impulse_check',proof:unique(rows.flatMap(q=>proof(q.p))),confirmed:false,scoreEligible:false,identityCertified:!!id,calibrationCertified:cert,deltaVelocity:dv,velocityErrorBound:velocityError,preVelocity:a.v,postVelocity:b.v};
 // Independent observed racket-head surface (not player proximity). Keep
 // even matched impulses advisory: legal contact and exact contact are separate.
 const matches=racketObservations.filter(q=>q?.source==='independent_racket_observation'&&q.observed===true&&typeof q.playerId==='string'&&q.playerId&&typeof q.proof==='string'&&q.proof&&finite(q.t)&&Math.abs(q.t-mid.t)<=.02&&finite(q.readyAt)&&q.readyAt>=q.t&&vec(q.xyz,3)&&finite(q.sigma)&&q.sigma>0&&q.sigma<=.1&&norm(q.xyz.map((x,i)=>x-p[i]))<=.15+q.sigma);
 evidence.racketSupport=matches.map(q=>({playerId:q.playerId,t:q.t,proof:q.proof,readyAt:q.readyAt}));
 evidence.readyAt=Math.max(evidence.readyAt,...matches.map(q=>q.readyAt));
 return {status:matches.length===1?'racket_supported_unverified':'impulse_only',reason:matches.length===1?'contact_legality_and_identity_require_independent_verification':matches.length?'ambiguous_racket_support':'racket_pixels_unavailable',evidence};
}
// Full frame census; frame completeness is separate from coverage of game
// events. A gap or unresolved identity blocks the latter.
function createSourceAudit({allowSingleMissing=false}={}){
 let frames=0,stereo=0,usable=0,run=[],longest=0,current=0,last=-Infinity,lastGood=null,maxGap=0;
 const contacts=[],reasons={},racketCandidates=[],racketReasons={};let lastEvent=-Infinity,lastRacket=-Infinity,bridgedMissing=0;
 function push(row){
  if(row.frame!==frames||!finite(row.t)||row.t<=last)throw Error('noncontiguous source census');
  frames++;last=row.t;
  const p=row.modes?.['rate-aware']?.source?.p;
  if(p)stereo++;
  if(!raw(p)){
   // A missing frame is not an observation. Keep the prior measured rows
   // for at most one absent frame, never across a rejected measurement.
   current=0;
   if(!(allowSingleMissing&&!p&&run.length&&row.frame-run.at(-1).p.frame===1&&row.t-run.at(-1).t<=.025))run=[];
   return;
  }
  if(p.frame!==row.frame){reasons.source_frame_mismatch=(reasons.source_frame_mismatch??0)+1;run=[];current=0;return;}
  usable++;if(lastGood!==null)maxGap=Math.max(maxGap,row.t-lastGood);lastGood=row.t;
  const q={t:row.t,readyAt:Math.max(row.t,p.readyAt??row.t),p};
  if(run.length&&(q.t-run.at(-1).t>.045||p.gopro_frame<=run.at(-1).p.gopro_frame)){run=[];current=0;}
  if(run.length&&q.p.frame-run.at(-1).p.frame>1){
   const prev=run.at(-1).p;
   // For recovered rows require same local pair IDs. They are conditional,
   // never an independent identity certificate.
   if(!allowSingleMissing||q.p.frame-prev.frame!==2||
      !Array.isArray(prev.trackIds)||!Array.isArray(p.trackIds)||
      prev.trackIds.length!==2||p.trackIds.length!==2||
      !prev.trackIds.every((id,i)=>Number.isInteger(id)&&id===p.trackIds[i]))run=[];
   else bridgedMissing++;
  }
  current++;longest=Math.max(longest,current);run.push(q);if(run.length>7)run.shift();
  if(run.length<7)return;
  const rr=assessRacketImpulse(run);racketReasons[rr.reason??rr.status]=(racketReasons[rr.reason??rr.status]??0)+1;
  if(rr.evidence&&rr.evidence.t-lastRacket>.09){racketCandidates.push(rr);lastRacket=rr.evidence.t;}
  // Only test windows where a visible reversal is possible.
  const a=run[2].p.xyz,b=run[3].p.xyz,c=run[4].p.xyz;
  if(![1,2].some(j=>(b[j]-a[j])*(c[j]-b[j])<0))return;
  const r=assessContact(run);reasons[r.reason??r.status]=(reasons[r.reason??r.status]??0)+1;
  if(r.evidence&&r.evidence.t-lastEvent>.09){contacts.push(r);lastEvent=r.evidence.t;}
 }
 function report(){return {frames,stereo,usable,allowSingleMissing,bridgedMissing,usableFraction:frames?usable/frames:0,longestUsableRun:longest,maxInternalGap:maxGap,contacts:contacts.slice(),racketCandidates:racketCandidates.slice(),racketReasons:{...racketReasons},reasons:{...reasons},verifiedContacts:0,identityCertified:false,coverageComplete:false,limitations:['Original stereo evidence only; no calibration, surface or identity certificates in current archive.','Frame coverage is not rally coverage.','No automatic racket legality or service verification from these inputs.']};}
 return {push,report};
}
// Verified service fact adapter. Values remain unknown unless supported by
// separately observed, time-bounded facts. It cannot infer legality from an
// underhand pose or lack of a detection.
function verifyServiceFacts({id,t,readyAt,ballId,facts,coverage}={}){
 const review=reason=>({status:'review',reason});
 if(typeof id!=='string'||!id||typeof ballId!=='string'||!ballId||!finite(t)||!finite(readyAt)||readyAt<t||!coverage||coverage.complete!==true||coverage.ballId!==ballId||coverage.source!=='independent_rally_coverage'||!finite(coverage.start)||!finite(coverage.end)||coverage.start>=t||coverage.end<t||coverage.end>readyAt||!coverage.proof)return review('service_coverage_unverified');
 const values={},refs=[coverage.proof];
 const keys=['receiverReady','receiverAttemptedReturn','feetLegal','preHitBounceLegal','preHitBallInBox','heightLegal','footGrounded','missedIntentionalSwing','netTouched','playerHitAfterNet','serverTeamBodyHit','receiverHitBeforeBounce','firstBounce','fenceBeforeSecondBounce','directDoorExit','outsideAuthorized'];
 for(const k of keys){
  const supplied=facts?.[k],observations=Array.isArray(supplied)?supplied:[supplied];
  const valid=observations.filter(q=>q?.observed===true&&q.source==='independent_service_observation'&&q.ballId===ballId&&finite(q.t)&&q.t>=coverage.start&&q.t<=coverage.end&&finite(q.readyAt)&&q.readyAt>=q.t&&q.readyAt<=readyAt&&typeof q.proof==='string'&&q.proof&&(k==='firstBounce'?['correct_box','wrong_box','own'].includes(q.value):typeof q.value==='boolean'));
  if(new Set(valid.map(q=>q.value)).size>1)return review('conflicting_service_evidence:'+k);
  if(valid.length){values[k]=valid[0].value;refs.push(...valid.map(q=>q.proof));}
 }
 const d=require('../rally/fip-service').judgeService({...values,confirmed:true,coverageComplete:true});
 if(d.status==='review')return review(d.reason);
 return {status:'verified',decision:d,event:{id,t,readyAt,ballId,kind:'serve_facts',facts:values,coverageComplete:true,confirmed:true,source:'independent_verified_sensor',proof:unique(refs)}};
}
module.exports={assessContact,assessRacketImpulse,createSourceAudit,verifyServiceFacts};
