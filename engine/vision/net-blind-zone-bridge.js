'use strict';
// Net-centre handoff hypothesis. No synthetic rays or awards.
function fitBridge(before, after, asOf, history=[]) {
 const result=(status,extra={})=>({status,...extra,confirmed:false,identityCertified:false,scoreEligible:false,newMeasurement:false});
 const finite=Number.isFinite, eps=1e-8, maxSpeed=45, ballRadius=.0325, tape=.88;
 if(!Array.isArray(before)||!Array.isArray(after)||before.length!==3||after.length!==3||!finite(asOf))return result('insufficient_anchors');
 const a=before.concat(after);
 if(a.some((p,i)=>!finite(p.t)||!finite(p.readyAt)||p.readyAt<p.t-eps||p.readyAt>asOf+eps||i&&p.t<=a[i-1].t||!Array.isArray(p.xyz)||p.xyz.length!==3||!p.xyz.every(finite)||p.xyz[0]<0||p.xyz[0]>10||p.xyz[1]<0||p.xyz[1]>20||p.xyz[2]<ballRadius||p.xyz[2]>7||!finite(p.sigma)||p.sigma<=0||p.sigma>.15||!Array.isArray(p.ids)||p.ids.length!==2||p.ids.some(id=>typeof id!=='string'||!id)))return result('invalid_anchors');
 const ids=a.flatMap(p=>p.ids);if(new Set(ids).size!==ids.length)return result('duplicate_evidence');
 const side=p=>Math.sign(p.xyz[1]-10),s=side(a[0]),gap=a[3].t-a[2].t;
 if(!s||before.some(p=>side(p)!==s)||after.some(p=>side(p)!==-s)||a.some(p=>Math.abs(p.xyz[1]-10)<=2*p.sigma))return result('ambiguous_handoff');
 if(gap<=.12||gap>.5+eps||[a[1].t-a[0].t,a[2].t-a[1].t,a[4].t-a[3].t,a[5].t-a[4].t].some(d=>d>.061||d<.008)||a[2].t-a[0].t<.025||a[5].t-a[3].t<.025)return result('gap_outside_budget');
 const epoch=a[2].t;
 function fit(ps){
  const q=ps.map(p=>({t:p.t-epoch,w:1/Math.max(.015,p.sigma)**2,v:p.xyz.map((x,j)=>x+(j===2?4.905*(p.t-epoch)**2:0))}));
  const sw=q.reduce((n,p)=>n+p.w,0),m=q.reduce((n,p)=>n+p.w*p.t,0)/sw,ss=q.reduce((n,p)=>n+p.w*(p.t-m)**2,0);
  if(ss<eps)return null;
  const mean=[0,1,2].map(j=>q.reduce((n,p)=>n+p.w*p.v[j],0)/sw),v=mean.map((x,j)=>q.reduce((n,p)=>n+p.w*(p.t-m)*(p.v[j]-x),0)/ss);
  const pos=t=>mean.map((x,j)=>x+v[j]*(t-m)-(j===2?4.905*t*t:0)),vel=t=>v.map((x,j)=>x-(j===2?9.81*t:0)),sigma=t=>Math.sqrt(1/sw+(t-m)**2/ss);
  const residual=Math.max(...ps.map(p=>Math.hypot(...pos(p.t-epoch).map((x,j)=>x-p.xyz[j]))/Math.max(.015,p.sigma)));
  return {pos,vel,sigma,residual,velocitySigma:Math.sqrt(1/ss)};
 }
 const f=fit(a),l=fit(before),r=fit(after);
 if(!f||!l||!r||Math.max(f.residual,l.residual,r.residual)>3)return result('inconsistent_flight');
 const vy=f.vel(0)[1];if(Math.abs(vy)<1||Math.sign(vy)!==-s)return result('inconsistent_direction');
 const tc=(10-f.pos(0)[1])/vy;
 if(tc<0||tc>gap)return result('crossing_outside_gap');
 const dv=Math.hypot(...l.vel(tc).map((x,j)=>x-r.vel(tc)[j]));
 if(dv>3*Math.hypot(l.velocitySigma,r.velocitySigma)+2)return result('inconsistent_velocity');
 if(a.some(p=>Math.hypot(...f.vel(p.t-epoch))>maxSpeed))return result('speed_limit');
 const xyz=f.pos(tc),v=f.vel(tc);
 // Conditional gravity-only model envelope: measurement uncertainty plus
 // explicit allowance for unmodelled acceleration, not a calibrated CI.
 const modelAllowance=.025+4*gap*gap/8;
 const err=3*Math.max(f.sigma(tc),.015)+modelAllowance;
 const timeError=err/Math.abs(vy),heightError=err+Math.abs(v[2])*timeError+4.905*timeError*timeError;
 if(tc-timeError<0||tc+timeError>gap||xyz[0]-err<ballRadius||xyz[0]+err>10-ballRadius)return result('ambiguous_geometry');
 const lo=xyz[2]-heightError-ballRadius,hi=xyz[2]+heightError+ballRadius;
 const evidence={t:epoch+tc,readyAt:Math.max(...a.map(p=>p.readyAt)),xyz:[xyz[0],10,xyz[2]],side:-s,gapSeconds:gap,observationIds:ids,heightEnvelope:[lo,hi],timeEnvelope:[epoch+tc-timeError,epoch+tc+timeError],maxNormalizedResidual:f.residual,assumptions:['same_ball_unverified','uninterrupted_flight_unverified','gravity_model_conditional'],source:'net_blind_zone_bridge'};
 if(lo>tape){
  const hidden=history.filter(p=>p.t>epoch&&p.t<a[3].t);
  // Reuse the stereo fit only for genuinely empty, unopposed ticks.
  if(lo>.92&&hidden.length&&hidden.every(p=>!p.blocked&&!p.rayEvidence.length)){
   const positions=hidden.map(({t})=>({t,readyAt:asOf,xyz:f.pos(t-epoch),
    sigma:Math.max(.015,f.sigma(t-epoch)),observed:false,confirmed:false,scoreEligible:false}));
   if(positions.every(({xyz:[x,y,z],sigma})=>Math.min(x,10-x,y,20-y,z,7-z)>ballRadius+modelAllowance+3*sigma))
    Object.assign(evidence,{from:epoch,to:a[3].t,positions,observed:false});
  }
  return result('conditional_clear_crossing',evidence);
 }
 if(hi<tape)return result('conditional_below_tape',evidence);
 return result('ambiguous_tape_clearance',evidence);
}

const {uniqueStereo,valid}=require('./ray-flight'),{cameras,camerasForMount,project}=require('./observability');
function anchorFromRow(f,rig=cameras){
 const raw=f.candidates??f.rayEvidence??[];
 if(raw.length!==2||!Number.isFinite(f.t)||!Number.isFinite(f.readyAt))return null;
 const cs=raw.map(r=>rig.find(c=>c.id===r.camera));
 if(cs.some(c=>!c)||cs[0].id===cs[1].id||cs[0].side!==cs[1].side)return null;
 if(raw.some((r,i)=>!valid(r)||r.side!==cs[i].side||r.predicted||r.provenance!=='input_ray'||typeof r.observationId!=='string'||!r.observationId||!Number.isFinite(r.readyAt)||r.readyAt<f.t||r.readyAt>f.readyAt+1e-8||Math.hypot(...r.origin.map((x,j)=>x-cs[i].o[j]))>1e-6))return null;
 const q=uniqueStereo(raw);
 if(!q||!cs.every(c=>project(c,q.xyz).qualified))return null;
 return {t:f.t,readyAt:f.readyAt,xyz:q.xyz,sigma:q.sigma,ids:raw.map(r=>r.observationId)};
}
function createNetBridgeAudit({mountSide=0,mountGap=.015,mountDepth=.06,retainEvents=true}={}){
 const rig=camerasForMount(mountSide,mountGap,mountDepth);
 let recent=[],before=null,pending=[],last=-Infinity;
 const counts={},events=[];
 function push(f,history=[]){
  if(!Number.isFinite(f.t)||f.t<=last)throw Error('nonmonotonic bridge clock');last=f.t;
  if(before&&f.t-before.at(-1).t>.5+.13){before=null;pending=[];}
  const p=anchorFromRow(f,rig);if(!p)return;
  const prev=recent.at(-1),side=q=>Math.sign(q.xyz[1]-10);
  if(prev&&side(prev)!==side(p)){
   before=recent.length===3?recent.slice():null;pending=before?[p]:[];recent=[p];
  }else{
   if(prev&&p.t-prev.t>.061){recent=[];before=null;pending=[];}
   recent.push(p);recent=recent.slice(-3);
   if(before)pending.push(p);
  }
  if(before&&pending.length===3){
   const q=fitBridge(before,pending,Math.max(...before.concat(pending).map(x=>x.readyAt)),history);
   counts[q.status]=(counts[q.status]??0)+1;
   if(retainEvents&&q.observationIds)events.push(q);
   before=null;pending=[];
   return q;
  }
 }
 return {push,report:()=>({counts:{...counts},events:events.slice(),confirmed:false,scoreEligible:false})};
}
module.exports={fitBridge,anchorFromRow,createNetBridgeAudit};
