'use strict';
const assert=require('node:assert/strict');
const {assessContact,createSourceAudit,verifyServiceFacts}=require('../engine/integration/contact-verification');
function rows(kind='ground',cert=false){
 return Array.from({length:7},(_,i)=>{
 const d=(i-3)*.02,t=1+d, z=.0325+(d<0?-5:3)*d-.5*9.81*d*d;
 const xyz=kind==='ground'?[4+2*d,14+d,z]:kind==='wall'?[4+d,20-.0325+(d<0?5:-3)*d,1-.5*9.81*d*d]:[4+d,10-.0325+(d<0?5:-3)*d,1-.5*9.81*d*d];
 const p={source:'two_source_rays',xyz,a:[100+i,200],b:[300+i,400],frame:100+i,gopro_frame:200+i,sep:.01,clockResidual:.001,angle:.2};
 const q={t,readyAt:t+.8,p};
 if(cert)Object.assign(q,{identity:{ballId:'ball',source:'independent_ball_association',observed:true,ambiguous:false,proof:'id:'+i},calibration:{certified:true,proof:'cal',positionErrorBound:.002,clockErrorBound:.0001},surface:{certified:true,kind,proof:'survey'}});
 return q;
 });
}
let r=assessContact(rows());assert.equal(r.status,'supported_unverified');assert.equal(r.evidence.kind,'ground');assert.equal(r.evidence.confirmed,false);
r=assessContact(rows('ground',true));assert.equal(r.status,'verified');assert.equal(r.evidence.contactKind,'ground');assert.equal(r.evidence.ballId,'ball');assert.equal(r.evidence.confirmed,true);
r=assessContact(rows('wall',true));assert.equal(r.status,'verified');assert.equal(r.evidence.contactKind,'wall');
let q=rows('ground',true);q[2].identity.ballId='other';assert.equal(assessContact(q).reason,'identity_unresolved');
q=rows('ground',true);q[2].surface.certified=false;assert.equal(assessContact(q).reason,'surface_unsurveyed');
q=rows();q[1].p.source='virtual_ray';assert.equal(assessContact(q).reason,'missing_original_stereo_support');
q=rows();q[3].p.gopro_frame=q[2].p.gopro_frame;assert.equal(assessContact(q).reason,'gap_or_reused_frame');
q=rows();q[3].p.xyz[0]+=1;assert.equal(assessContact(q).reason,'inconsistent_measured_arcs');
q=rows();q.forEach(x=>x.p.xyz[2]+=1);assert.equal(assessContact(q).reason,'no_unique_physical_contact');
q=rows();q[0].p.sep=.2;assert.equal(assessContact(q).reason,'missing_original_stereo_support');
const audit=createSourceAudit();const xs=rows();xs.forEach((x,i)=>audit.push({frame:i,t:x.t,modes:{'rate-aware':{source:{p:{...x.p,frame:i,readyAt:x.readyAt}}}}}));audit.push({frame:7,t:1.08});
assert.equal(audit.report().frames,8);assert.equal(audit.report().usable,7);assert.equal(audit.report().coverageComplete,false);assert.equal(audit.report().verifiedContacts,0);assert.equal(audit.report().contacts.length,1);
assert.throws(()=>audit.push({frame:9,t:2}));
const values={receiverReady:true,receiverAttemptedReturn:false,feetLegal:true,preHitBounceLegal:true,preHitBallInBox:true,heightLegal:true,footGrounded:true,missedIntentionalSwing:false,netTouched:false,playerHitAfterNet:false,serverTeamBodyHit:false,receiverHitBeforeBounce:false,firstBounce:'correct_box',fenceBeforeSecondBounce:false,directDoorExit:false};
const input={id:'s',t:2,readyAt:3,ballId:'ball',coverage:{complete:true,ballId:'ball',source:'independent_rally_coverage',start:1,end:2.5,proof:'coverage'},facts:Object.fromEntries(Object.entries(values).map(([k,value])=>[k,{value,observed:true,source:'independent_service_observation',ballId:'ball',t:2,readyAt:2.5,proof:k}]))};
r=verifyServiceFacts(input);assert.equal(r.status,'verified');assert.equal(r.decision.status,'legal');
assert.equal(verifyServiceFacts({...input,coverage:{...input.coverage,complete:false}}).status,'review');
assert.equal(verifyServiceFacts({...input,facts:{...input.facts,heightLegal:{...input.facts.heightLegal,observed:false}}}).reason,'service_motion_unknown');
assert.equal(verifyServiceFacts({...input,facts:{...input.facts,feetLegal:{...input.facts.feetLegal,value:false}}}).decision.status,'fault');
assert.equal(verifyServiceFacts({...input,facts:{...input.facts,firstBounce:{...input.facts.firstBounce,ballId:'other'}}}).reason,'first_bounce_unknown');
const conflict={...input,facts:{...input.facts,heightLegal:[input.facts.heightLegal,{...input.facts.heightLegal,value:false,proof:'contradictory_view'}]}};
assert.equal(verifyServiceFacts(conflict).reason,'conflicting_service_evidence:heightLegal');
assert.equal(verifyServiceFacts({...conflict,facts:{...conflict.facts,heightLegal:[input.facts.heightLegal,{...input.facts.heightLegal,value:false,readyAt:4}]}}).decision.status,'legal');
console.log('Contact verification component checks passed');
