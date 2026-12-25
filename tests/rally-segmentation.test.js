'use strict';
const assert=require('node:assert/strict');
const {createRallySegmentation}=require('../engine/integration/rally-segmentation');
const players=(t,flip=false,ids=true)=>({t,players:[{xy:[3,2],side:-1},{xy:[7,4],side:-1},{xy:[7,17],side:1},{xy:[3,16],side:1}].map((p,i)=>({...p,...(ids?{id:'p'+(flip?(i+2)%4:i),team:flip?1-Math.floor(i/2):Math.floor(i/2)}:{})}))});
const ball=(t,y,id=1)=>({trackId:id,xyz:[3,y,.9],sigma:.02,observed:true,observationIds:[t+'/a',t+'/b']});
const sample=(t,selected=null,p=players(t))=>({t,readyAt:t+.1,selected,players:p});
const stream=Array.from({length:11},(_,i)=>sample(i/10));
stream.push(sample(1.1,ball(1.1,2)),sample(1.2,ball(1.2,2.8)));
for(let i=13;i<=21;i++)stream.push(sample(i/10,ball(i/10,2.8+(i-12)*.85)));
for(let i=22;i<=34;i++)stream.push(sample(i/10));
for(let i=35;i<=44;i++)stream.push(sample(i/10,null,players(i/10,true)));
const a=createRallySegmentation();for(const f of stream)a.push(f);
const r=a.report();
assert.equal(r.frames,stream.length);
assert.equal(r.counts.serve_attempt_candidate,1);
assert.equal(r.counts.rally_start_candidate,1);
assert.equal(r.counts.tracking_gap,1);
assert.equal(r.counts.rally_end_candidate,1);
assert.equal(r.counts.side_change_candidate,1);
assert.equal(r.attempts.length,1);
assert.equal(r.attempts[0].endCandidate.latest>=r.attempts[0].lastMotion,true);
assert.equal(r.officialScore,null);
assert(r.events.every(e=>!e.confirmed&&!e.scoreEligible&&e.readyAt>=e.t));
assert.equal(r.events.find(e=>e.kind==='rally_end_candidate').winner,null);
const b=createRallySegmentation();for(const f of stream)b.push({...f,players:players(f.t,f.t>=3.5,false)});assert.equal(b.report().counts.side_change_candidate,undefined);
const c=createRallySegmentation();for(let i=0;i<60;i++)c.push(sample(i/10,null,null));assert.equal(c.report().events.length,0);assert.equal(c.report().phase,'unknown');
const d=createRallySegmentation();for(let i=0;i<20;i++)d.push(sample(i/10,null,players(0)));assert.equal(d.report().counts.pause_candidate,undefined);
const e=createRallySegmentation();for(const f of stream.slice(0,11))e.push(f);e.push(sample(1.1,ball(1.1,2,1)));e.push(sample(1.2,ball(1.2,2.8,2)));assert.equal(e.report().counts.serve_attempt_candidate,undefined);
assert.throws(()=>a.push(stream.at(-1)));
console.log('Rally segmentation: serve, cross-net, uncertain gap, pause, side mapping and missing evidence passed');

function exchange(second=1){
 const s=createRallySegmentation();
 for(const [t,y] of [[0,5],[.05,5.5],[.1,6]])s.push(sample(t,ball(t,y,1),null));
 for(const [t,y] of [[1,5],[1.05,4.5],[1.1,4]]){
  s.push({...sample(t,ball(t,10+second*y,2),null),
   ...(t===1.1?{swingCues:[{t:.99,kind:'pose_swing_candidate',readyAt:1.15}],
     racketCue:{t:1.02,status:'supported_unverified',readyAt:1.15}}:{})});
 }
 return s;
}
assert.equal(exchange(-1).report().events.length,0);
const inferred=exchange();
assert.equal(inferred.report().counts.serve_attempt_candidate,undefined);
assert.equal(inferred.report().counts.exchange_candidate,1);
assert.equal(inferred.report().attempts[0].serveObserved,false);
assert.equal(inferred.report().attempts[0].side,null);
const start=inferred.report().events.find(q=>q.kind==='rally_start_candidate');
assert.equal(start.serveLegality,null);
assert.equal(start.racketCandidate,1.02);
assert.equal(start.swingCandidate,.99);
const endCue={id:'break-1',t:1.1,readyAt:1.72,status:'point_end_candidate',reason:'motion_break_after_activity',rankingScore:.4};
const ended=inferred.push({...sample(1.7,null,null),endingCue:endCue});
assert.equal(ended.length,1);
assert.equal(ended[0].kind,'rally_end_candidate');
assert.equal(ended[0].attemptId,start.attemptId);
assert.equal(ended[0].conditionalWinnerSide,null);
assert.equal(inferred.push({...sample(1.8,null,null),endingCue:endCue}).length,0);
assert(inferred.report().events.every(q=>!q.confirmed&&!q.scoreEligible));

const external=createRallySegmentation();
const service={kind:'serve_departure_candidate',t:0,side:-1,readyAt:.12,playerTracklet:3};
assert.equal(external.push({...sample(.01,null,null),serveCue:service}).length,0);
assert.equal(external.push({...sample(.04,null,null),serveCue:service})[0].kind,'serve_attempt_candidate');
assert.equal(external.push({...sample(.06,null,null),serveCue:service}).length,0);
const double={kind:'double_bounce_candidate',t:1.5,readyAt:1.6,firstBounce:{t:1,side:1},secondBounce:{t:1.5,side:1},conditionalWinnerSide:-1};
const candidate=external.push({...sample(1.55,null,null),bounceCue:double})[0];
assert.equal(candidate.kind,'rally_end_candidate');
assert.equal(candidate.winner,null);
assert.equal(candidate.conditionalWinnerSide,-1);
assert.equal(candidate.scoreEligible,false);
console.log('Segmentation: opposing flights without serve, cues, duplicate guard and conditional winner passed');

function mono({changeId=false,predicted=false,late=false,displaced=false}={}){
 const s=createRallySegmentation();
 s.push(sample(0,ball(0,12),null));
 s.push(sample(.04,ball(.04,12.4),null));
 const bearing={camera:'1:0',side:1,origin:[.075,-.06,.76],direction:[12.8-10-.075,(displaced?8:3)-5+.06,.9-.76],
  angularSigma:.0001,readyAt:late?1:.1,provenance:'input_ray',predicted,observationId:'mono'};
 const selected={...ball(.08,12.8,changeId?2:1),observationIds:['mono']};
 s.push({...sample(.08,selected,null),candidates:[bearing]});
 return s.report();
}
assert.equal(mono().counts.mono_support_candidate,1);
assert.equal(mono().counts.rally_start_candidate,undefined);
for(const flag of ['changeId','predicted','late','displaced'])assert.equal(mono({[flag]:true}).events.length,0);
console.log('Segmentation: short compatible mono support only, no single-ray depth or crossing passed');

const returned=createRallySegmentation();
returned.push({...sample(.04,ball(.04,3),null),serveCue:service});
returned.push(sample(.10,ball(.10,3.8),null));
returned.push(sample(.7,null,null));
returned.push(sample(.75,ball(.75,9.1),null));
returned.push(sample(.8,ball(.8,9.6),null));
assert.equal(returned.report().counts.tracking_resumed_candidate,1);
returned.push({...sample(.9,null,null),endingCue:{...endCue,t:.1,readyAt:.85}});
assert.equal(returned.report().counts.rally_end_candidate,undefined);
const noStart=createRallySegmentation();
for(const t of [1.71,1.75])noStart.push({...sample(t,null,null),endingCue:endCue});
assert.equal(noStart.report().counts.unlinked_end_candidate,1);
assert.equal(noStart.report().attempts.length,0);
console.log('Segmentation: tracking recovery vetoes stale endings and repeated unlinked cues are idempotent');

// MHT may restart its IDs even when the direct measured rays are usable.
// The exchange cue must survive that change without certifying identity.
{
 const {camerasForMount}=require('../engine/vision/observability');
 const seg=createRallySegmentation(),rig=camerasForMount(1);
 for(let i=0;i<60;i++){
  const t=i*.02,s=i<10?1:-1;
  if(i>=10&&i<45)continue;
  const d=i<10?t:t-.9,p=[6,10+s*(4-8*d),1.2-4.905*d*d];
  const candidates=rig.filter(c=>c.side===s).map(c=>({camera:c.id,side:c.side,origin:c.o,direction:[p[1]-10-c.o[0],p[0]-5-c.o[1],p[2]-c.o[2]],angularSigma:.0005,observationId:t+'/'+c.id,provenance:'input_ray',readyAt:t+.01}));
  seg.push({t,readyAt:t+.05,candidates,selected:{xyz:p,sigma:.01,observed:true,trackId:i,observationIds:candidates.map(c=>c.observationId)}});
 }
 assert.equal(seg.report().counts.rally_start_candidate,1);
 assert.equal(seg.report().counts.exchange_candidate,1);
 assert(seg.report().events.every(e=>!e.confirmed&&!e.scoreEligible));
 console.log('Direct pair movement survives MHT ID changes without claiming identity');
}

// Both default construction and Live Runtime must tolerate the archived
// 500ms player cadence. Do not interpolate or invent player observations.
{
 const s=createRallySegmentation(),legacy=createRallySegmentation({playerMaxGap:.35});
 for(let i=0;i<80;i++){
  const t=i*.02,p=players(Math.floor(i/25)*.5);
  s.push(sample(t,null,p));legacy.push(sample(t,null,p));
 }
 assert.equal(s.report().counts.pause_candidate,1);
 assert.equal(legacy.report().counts.pause_candidate,undefined);
 console.log('Default player cadence: 500ms context preserved, legacy 350ms gate loses it');
}

// A coarse stereo depth fluctuation at floor height is not a new return.
function departureWithNoise(sigma,z,travel){
 const seg=createRallySegmentation({checkDepartureUncertainty:true});
 for(const [t,y] of [[0,5],[.05,5.5],[.1,6]])seg.push(sample(t,ball(t,y),null));
 for(let j=0;j<3;j++){
  const t=1+j*.02;
  seg.push(sample(t,{...ball(t,15,2),sigma,xyz:[3,15-travel*j/2,j===0?z:.08]},null));
 }
 return seg.report().counts.exchange_candidate??0;
}
assert.equal(departureWithNoise(.29,.03,.54),0);
assert.equal(departureWithNoise(.02,-.02,.54),0);
assert.equal(departureWithNoise(.02,.03,.54),1);
assert.equal(departureWithNoise(.29,.03,1),1);
