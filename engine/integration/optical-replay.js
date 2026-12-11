// A single ray constrains direction, not depth. Preserve it for later
// evidence fusion, without promoting it to an observed 3D position.
function opticalRayEvidence(rays){
 return rays.map(r=>({camera:r.camera,side:r.side,origin:r.origin.slice(),direction:r.direction.slice(),angularSigma:r.angularSigma}));
}
function trackOpticalFrames(frames,cameras,{triangulate,createTracker,ray,angularSigma=.0005,imageWidth=1280,imageHeight=800}){
 if(!(Number.isFinite(imageWidth)&&imageWidth>0&&Number.isFinite(imageHeight)&&imageHeight>0&&Number.isFinite(angularSigma)&&angularSigma>0))throw Error('Invalid optical calibration');
 const xyz=v=>[v.x,v.y,v.z], by=new Map(cameras.map(c=>[c.id,c])),tracker=createTracker(),out=[];
 for(const f of frames){
  const rays=f.observations.filter(o=>o.occlusion!=='unknown'&&by.has(o.id)&&Number.isFinite(o.u)&&Number.isFinite(o.v)&&o.u>=0&&o.u<=(by.get(o.id).imageWidth??imageWidth)&&o.v>=0&&o.v<=(by.get(o.id).imageHeight??imageHeight)).map(o=>{const c=by.get(o.id);return {camera:c.id,side:c.s,origin:xyz(c.position),direction:xyz(ray(c,o)),angularSigma:c.angularSigma??angularSigma}});
  const validRays=rays.filter(r=>[...r.origin,...r.direction,r.angularSigma].every(Number.isFinite)&&r.angularSigma>0&&Math.hypot(...r.direction)>1e-9);
  rays.splice(0,rays.length,...validRays);
  const candidates=[];
  for(let i=0;i<rays.length;i++)for(let j=i+1;j<rays.length;j++){if(rays[i].side!==rays[j].side)continue;const p=triangulate([rays[i],rays[j]]);if(p&&Math.sign(p.position[0])===rays[i].side)candidates.push(p)}
  const step=tracker.step(f.t,candidates);
  out.push({...step,observations:rays.map(r=>r.camera),candidateCount:candidates.length,rayEvidence:opticalRayEvidence(rays),evidenceMode:step.observed?'stereo':rays.length===1?'mono':rays.length>1?'unresolved-multi':'none'});
 }
 return out;
}

// Offline, bounded, ray-constrained ballistic bridge. Never referee evidence.
// Delayed availability is explicit: the future stereo anchor must have arrived.
function fuseOpticalGaps(rows,{maxSpan=.12,maxResidual=.06,maxSpeed=45,maxAnchorSigma=.20}={}){
 const out=[];
 const norm=a=>Math.hypot(...a),sub=(a,b)=>a.map((x,i)=>x-b[i]),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
 const vector=a=>Array.isArray(a)&&a.length===3&&a.every(Number.isFinite);
 const anchor=a=>a?.observed===true&&a.evidenceMode==='stereo'&&vector(a.position)&&Number.isFinite(a.sigma)&&a.sigma>0&&a.sigma<=maxAnchorSigma&&a.trackId!=null;
 let left=-1;
 for(let right=0;right<rows.length;right++){
  if(!anchor(rows[right]))continue;
  const a=rows[left],b=rows[right];left=right;
  if(!anchor(a)||a.trackId!==b.trackId)continue;
  const dt=b.t-a.t;
  if(!(dt>0&&dt<=maxSpan+1e-9)||Math.sign(a.position[0])!==Math.sign(b.position[0])||norm(sub(b.position,a.position))/dt>maxSpeed)continue;
  const candidates=[];let rejected=false;
  for(let i=right-1;i>=0&&rows[i].t>a.t;i--){
   const f=rows[i];
   // A conflicting stereo observation or ambiguous multiview breaks the bridge.
   if(f.observed||f.status==='ambiguous'||f.evidenceMode==='unresolved-multi'){rejected=true;break;}
   if(f.evidenceMode!=='mono'||f.rayEvidence?.length!==1)continue;
   const ray=f.rayEvidence[0],elapsed=f.t-a.t,k=elapsed/dt;
   if(!vector(ray.origin)||!vector(ray.direction)||norm(ray.direction)<1e-9||!(ray.angularSigma>0&&Number.isFinite(ray.angularSigma))){rejected=true;break;}
   const predicted=a.position.map((x,j)=>x+(b.position[j]-x)*k+(j===2?4.905*elapsed*(dt-elapsed):0));
   const u=ray.direction.map(x=>x/norm(ray.direction)),depth=dot(sub(predicted,ray.origin),u);
   const p=ray.origin.map((x,j)=>x+u[j]*depth),residual=norm(sub(predicted,p));
   // Do not bridge impacts, cross-half handoffs or out-of-court geometry.
   if(depth<=0||Math.sign(p[0])!==ray.side||Math.sign(p[0])!==Math.sign(a.position[0])||Math.abs(p[0])>=9.96||Math.abs(p[1])>=4.96||p[2]<=.065||p[2]>12||residual>maxResidual){rejected=true;break;}
   candidates.push({t:f.t,readyAt:b.t,position:p,observed:false,confirmed:false,kind:'mono_bridge',trackId:a.trackId,camera:ray.camera,residual,anchorTimes:[a.t,b.t]});
  }
  if(!rejected)out.push(...candidates.reverse());
 }
 return out;
}

// Advisory net-loss candidate. Measured approach and measured descent are
// required; predicted contact alone never awards a point.
function detectNetLossCandidates(rows,fused=[],{rallyActiveAt=()=>false,maxGap=.12}={}){
 const out=[],seen=new Set();
 const measured=r=>r.observed===true&&r.evidenceMode==='stereo'&&Array.isArray(r.position)&&r.position.length===3&&r.position.every(Number.isFinite)&&r.sigma>0&&r.sigma<=.20;
 const obs=rows.filter(measured);
 for(let i=1;i<obs.length;i++){
  const a=obs[i-1],b=obs[i],side=Math.sign(b.position[0]),dt=b.t-a.t;
  if(!side||a.trackId==null||a.trackId!==b.trackId||Math.sign(a.position[0])!==side||!(dt>0&&dt<=maxGap+1e-9))continue;
  const speed=side*(a.position[0]-b.position[0])/dt;
  if(speed<3||speed>45||Math.abs(b.position[0])<.08||Math.abs(b.position[0])>.65)continue;
  const hitDt=(Math.abs(b.position[0])-.0325)/speed;
  if(hitDt<0||hitDt>.12)continue;
  const hit=b.t+hitDt, y=b.position[1]+(b.position[1]-a.position[1])/dt*hitDt;
  const z=b.position[2]+((b.position[2]-a.position[2])/dt-4.905*dt)*hitDt-4.905*hitDt*hitDt;
  if(Math.abs(y)>4.8||z<.10||z>.88+.04*Math.abs(y)/5+.0325||!rallyActiveAt(a.t))continue;
  const after=obs.filter(p=>p.t>hit&&p.t<=hit+.30);
  const c=after.find(p=>p.trackId===b.trackId&&Math.sign(p.position[0])===side&&Math.abs(p.position[0])<=.85&&p.position[2]<z-.12);
  if(!c)continue;
  const d=after.find(p=>p.t>c.t&&p.t-c.t<=maxGap+1e-9&&p.trackId===c.trackId&&Math.sign(p.position[0])===side&&Math.abs(p.position[0])<=.85&&p.position[2]<c.position[2]-.03);
  if(!d||seen.has(b.trackId))continue;
  const readyAt=hit+.30;
  if((rows.at(-1)?.t??-Infinity)<readyAt)continue;
  const window=rows.filter(p=>p.t>=a.t&&p.t<=readyAt);
  if(window.some(p=>p.status==='ambiguous'||p.evidenceMode==='unresolved-multi'||(p.observed&&(!measured(p)||Math.sign(p.position[0])!==side||p.trackId!==b.trackId))||p.rayEvidence?.some(ray=>ray.side===-side)))continue;
  const support=fused.filter(p=>p.trackId===b.trackId&&p.t>=a.t&&p.t<=b.t&&p.readyAt<=readyAt);
  seen.add(b.trackId);out.push({kind:'net_loss_candidate',t:hit,readyAt,side,winnerSide:-side,confirmed:false,detail:'Measured approach and same-side descent; contact inferred',evidence:{approach:[a.t,b.t],descent:[c.t,d.t],fused:support.map(p=>p.t)}});
 }
 return out;
}

// The ball center is at least one radius inside its half. A downward ray
// gives a conservative upper height bound without guessing its depth.
// The component margin approximates a three-sigma angular envelope.
function monoUpperHeight(ray,side,radius=.0325){
 if(!ray||ray.side!==side||![-1,1].includes(side)||!Array.isArray(ray.origin)||!Array.isArray(ray.direction)||ray.origin.length!==3||ray.direction.length!==3||![...ray.origin,...ray.direction,ray.angularSigma].every(Number.isFinite)||ray.angularSigma<=0)return null;
 const n=Math.hypot(...ray.direction);if(n<1e-9)return null;
 const u=ray.direction.map(x=>x/n),e=3*ray.angularSigma,dx=side*u[0],dz=u[2],distance=radius-side*ray.origin[0];
 if(distance<0||dx<=e||dz+e>=0)return null;
 return ray.origin[2]+distance*(dz+e)/(dx+e);
}
// Pending candidate, not an impact or terminal event. Independent of a
// complete post-contact window; useful for locating truncated replay clips.
function detectNetReversalCandidates(rows,{rallyActiveAt=()=>false,maxGap=.12}={}){
 const measured=r=>r?.observed===true&&r.evidenceMode==='stereo'&&Array.isArray(r.position)&&r.position.length===3&&r.position.every(Number.isFinite)&&r.sigma>0&&r.sigma<=.20;
 const obs=rows.filter(measured),out=[],seen=new Set();
 for(let i=1;i+1<obs.length;i++){
  const a=obs[i-1],b=obs[i],c=obs[i+1],side=Math.sign(b.position[0]),id=b.trackId,dt=b.t-a.t,dt2=c.t-b.t;
  if(!side||id==null||a.trackId!==id||c.trackId!==id||seen.has(id)||Math.sign(a.position[0])!==side||Math.sign(c.position[0])!==side||!(dt>0&&dt<=maxGap+1e-9&&dt2>0&&dt2<=maxGap+1e-9))continue;
  const incoming=side*(a.position[0]-b.position[0])/dt,outgoing=side*(c.position[0]-b.position[0])/dt2;
  if(incoming<3||incoming>45||outgoing<.8||outgoing>45||Math.abs(b.position[0])>.45||Math.abs(c.position[0])>.85||Math.abs(b.position[1])>4.8||b.position[2]>.93||b.position[2]<.10||c.position[2]>=b.position[2]-.035||!rallyActiveAt(a.t))continue;
  const hitDt=(Math.abs(b.position[0])-.0325)/incoming;
  if(hitDt<0||hitDt>dt2)continue;
  for(const m of rows){
   if(m.t<=c.t||m.t-c.t>maxGap+1e-9||m.trackId!==id||m.evidenceMode!=='mono'||m.rayEvidence?.length!==1)continue;
   const upper=monoUpperHeight(m.rayEvidence[0],side);
   if(upper===null||upper<.0325||upper>c.position[2]-.015)continue;
   const window=rows.filter(p=>p.t>=a.t&&p.t<=m.t);
   if(window.some(p=>p.status==='ambiguous'||p.evidenceMode==='unresolved-multi'||(p.observed&&(!measured(p)||Math.sign(p.position[0])!==side||p.trackId!==id))||p.rayEvidence?.some(ray=>ray.side===-side)))continue;
   seen.add(id);
   out.push({kind:'net_reversal_candidate',t:b.t+hitDt,readyAt:m.t,side,winnerSide:-side,confirmed:false,status:'requires_followup',detail:'Stereo reversal and monocular height bound; contact and point unresolved',evidence:{approach:[a.t,b.t],reversal:c.t,mono:m.t,upperHeight:upper}});
   break;
  }
 }
 return out;
}

// Advisory racket contact: measured velocity discontinuity plus uniquely
// localized observed racket. Player proximity alone is not contact proof.
function detectRacketContacts(rows,racketSamples=[],{maxGap=.12,maxSync=.04,maxDistance=.25,minImpulse=5}={}){
 const measured=r=>r?.observed===true&&r.evidenceMode==='stereo'&&Array.isArray(r.position)&&r.position.length===3&&r.position.every(Number.isFinite)&&r.sigma>0&&r.sigma<=.12;
 const obs=rows.filter(measured),out=[];
 const norm=v=>Math.hypot(...v),sub=(a,b)=>a.map((x,i)=>x-b[i]);
 for(let i=1;i+1<obs.length;i++){
  const a=obs[i-1],b=obs[i],c=obs[i+1],id=b.trackId,dt=b.t-a.t,dt2=c.t-b.t;
  if(id==null||a.trackId!==id||c.trackId!==id||!(dt>0&&dt<=maxGap+1e-9&&dt2>0&&dt2<=maxGap+1e-9))continue;
  const side=Math.sign(b.position[0]);
  // Conservative surface exclusion. Sparse samples cannot resolve a nearby
  // wall impact reliably; a real racket hit in this zone is also deferred.
  const margin=.30+3*Math.max(a.sigma,b.sigma,c.sigma);
  if(!side||[a,b,c].some(p=>Math.sign(p.position[0])!==side||Math.abs(p.position[0])<margin||Math.abs(p.position[0])>10-margin||Math.abs(p.position[1])>5-margin||p.position[2]<margin))continue;
  if(rows.some(p=>p.t>=a.t&&p.t<=c.t&&(p.status==='ambiguous'||p.evidenceMode==='unresolved-multi'||(p.observed&&!measured(p)))))continue;
  const v1=sub(b.position,a.position).map(x=>x/dt),v2=sub(c.position,b.position).map(x=>x/dt2);
  const delta=sub(v2,v1);delta[2]+=4.905*(dt+dt2);
  const impulse=norm(delta);
  const noise=3*Math.hypot(a.sigma/dt,b.sigma*(1/dt+1/dt2),c.sigma/dt2);
  if(impulse<Math.max(minImpulse,noise)||norm(v1)>60||norm(v2)>60)continue;
  const near=new Map();
  for(const p of racketSamples){
   if(p.observed!==true||p.playerId==null||p.side!==side||!Number.isFinite(p.t)||Math.abs(p.t-b.t)>maxSync+1e-9||p.t>c.t||!Array.isArray(p.position)||p.position.length!==3||!p.position.every(Number.isFinite)||!(p.sigma>0&&p.sigma<=.10))continue;
   const distance=norm(sub(p.position,b.position));
   if(distance>maxDistance+2*Math.hypot(p.sigma,b.sigma))continue;
   if(!near.has(p.playerId)||distance<near.get(p.playerId).distance)near.set(p.playerId,{...p,distance});
  }
  if(near.size!==1)continue;
  const p=[...near.values()][0];
  if(out.some(q=>q.trackId===id&&Math.abs(q.t-b.t)<.12))continue;
  out.push({kind:'racket_contact_candidate',t:b.t,readyAt:c.t,side,playerId:p.playerId,trackId:id,confirmed:false,detail:'Measured velocity change near uniquely observed racket',evidence:{ballTimes:[a.t,b.t,c.t],racketTime:p.t,distance:p.distance,impulse}});
 }
 return out;
}

// Movement context only; quiet players do not prove a point has ended.
function detectPlayerMotion(samples,{maxGap=.25,minDuration=.6,movingSpeed=.8,quietSpeed=.35,maxSpeed=8,allowAuthor=false}={}){
 const out=[];let previous=null,run=null,last=-Infinity;
 const valid=s=>s&&(s.source==='detected'||(allowAuthor&&s.source==='author'))&&Array.isArray(s.players)&&s.players.length===4&&new Set(s.players.map(p=>p.id)).size===4&&s.players.every(p=>p.id!=null&&Array.isArray(p.position)&&p.position.length===2&&p.position.every(Number.isFinite));
 for(const s of samples){
  if(!Number.isFinite(s.t)||s.t<=last)throw Error('Non-monotonic player samples');last=s.t;
  if(!valid(s)){previous=null;run=null;continue;}
  const a=previous;previous=s;
  if(!a||s.clipId!==a.clipId||s.t-a.t>maxGap+1e-9){run=null;continue;}
  const dt=s.t-a.t,old=new Map(a.players.map(p=>[p.id,p.position]));
  if(s.players.some(p=>!old.has(p.id))){run=null;continue;}
  const speeds=s.players.map(p=>Math.hypot(...p.position.map((x,i)=>x-old.get(p.id)[i]))/dt);
  if(speeds.some(v=>v>maxSpeed)){run=null;continue;}
  const kind=speeds.filter(v=>v>=movingSpeed).length>=2?'players_moving':speeds.every(v=>v<=quietSpeed)?'players_quiet':null;
  if(!kind){run=null;continue;}
  if(!run||run.kind!==kind)run={kind,start:a.t,count:0,emitted:false};
  run.count++;
  if(!run.emitted&&run.count>=3&&s.t-run.start>=minDuration-1e-9){
   out.push({kind,t:run.start,readyAt:s.t,clipId:s.clipId,confirmed:false,detail:'Movement context only; rally state unresolved',intervals:run.count});
   run.emitted=true;
  }
 }
 return out;
}

// Fuse advisory context, without assuming that movement means a live rally.
function fuseGameContext({serves=[],contacts=[],motion=[],net=[],maxContactAge=2}={}){
 const timeline=[...serves,...contacts,...motion,...net].filter(e=>Number.isFinite(e.t)&&Number.isFinite(e.readyAt)&&e.readyAt>=e.t).sort((a,b)=>a.readyAt-b.readyAt||a.t-b.t);
 const out=[];let lastServe=null,lastHit=null;
 for(const e of timeline){
  if(e.kind==='serve_candidate'){lastServe=e;lastHit=null;}
  if(e.kind==='racket_contact_candidate'&&(!lastHit||e.t>=lastHit.t))lastHit=e;
  if(e.kind==='players_quiet'){
   lastHit=null;lastServe=null;
   out.push({kind:'pause_candidate',t:e.t,readyAt:e.readyAt,confirmed:false,detail:'Quiet movement context; no terminal proof'});
  }
  if(e.kind==='net_loss_candidate'||e.kind==='net_reversal_candidate'){
   const hit=lastHit&&lastHit.t<=e.t&&e.t-lastHit.t<=maxContactAge?lastHit:null;
   const compatible=hit&&hit.side===e.side;
   const conflict=hit&&!compatible;
   out.push({kind:'point_review_candidate',t:e.t,readyAt:e.readyAt,confirmed:false,side:e.side,winnerSide:conflict?null:e.winnerSide,playerId:compatible?hit.playerId:null,status:conflict?'conflicting_contact':compatible?'contact_supported':'missing_contact',serveContext:lastServe&&lastServe.t<=e.t?lastServe.t:null,detail:'Advisory fusion; neither serve legality nor terminal outcome confirmed'});
  }
 }
 return out;
}

function makeOpticalReplay({frames,cameras,optics,core,initial=null,contextSamples=[],rallyActiveAt=()=>false,racketSamples=[],playerSamples=[]}){
 const tracked=trackOpticalFrames(frames,cameras,{...core,...(optics.calibration??{}),ray:optics.ray}),legacy=optics.judge(frames,cameras),stereo=optics.stereo(frames,cameras);
 const events=[],annotations=[];
 const fused=fuseOpticalGaps(tracked);
 const netCandidates=detectNetLossCandidates(tracked,fused,{rallyActiveAt});
 const netReversalCandidates=detectNetReversalCandidates(tracked,{rallyActiveAt});
 const racketContacts=detectRacketContacts(tracked,racketSamples);
 const playerMotion=detectPlayerMotion(playerSamples);
 annotations.push(...netCandidates,...netReversalCandidates,...racketContacts,...playerMotion);
 // Contextual attempts are advisory; never manufacture a confirmed serve.
 const detector=typeof detectServeAttempts==='function'?detectServeAttempts:
   (typeof module!=='undefined'&&module.exports&&typeof require==='function'?require('../vision/serve-detector.js').detectServeAttempts:null);
 const contextual=detector?detector(contextSamples):[];
 annotations.push(...contextual.map(e=>({...e,readyAt:e.readyAt??e.t})));
 const gameContext=fuseGameContext({serves:contextual,contacts:racketContacts,motion:playerMotion,net:[...netCandidates,...netReversalCandidates]});
 annotations.push(...gameContext);
 const add=(event,readyAt)=>events.push({event:{...event,id:"opt-"+(events.length+1),confirmed:true},readyAt});
 // Player identity and service order are supplied only in the labelled synthetic lab.
 // Real clips contain no verified initial match state or persistent identities.
 const m=initial?core.createMatchEngine(initial):null;
 if(m){
  for(const s of legacy.serveLog??[]){
   const state=m.snapshot(),side=state.serverTeam===state.nearTeam?-1:1,court=s.lane===-s.side?"right":"left";
   if(state.phase!=="await_serve")break;
   const near=stereo.filter(r=>r.t>=s.prep&&r.t<=s.prep+.43);
   const p=near[0]?.p,hit=p&&near.filter(r=>r.t<s.prep+.35&&Math.hypot(r.p.x-p.x,r.p.y-p.y)<.24&&r.p.z>.27&&r.p.z<1.04).at(-1);
   const leave=hit&&near.find(r=>r.t>hit.t&&r.t-hit.t<.15&&-s.side*(r.p.x-hit.p.x)>.28&&-s.side*(r.p.x-hit.p.x)/(r.t-hit.t)>4.4);
   if(!leave||s.side!==side||court!==state.serviceCourt){add({kind:"unresolved_end",t:s.readyAt},s.readyAt);m.consume(events.at(-1).event);break;}
   const ballId="synthetic-attempt-"+events.length;
   add({kind:"serve",t:leave.t,playerId:state.server,court,ballId},s.readyAt);m.consume(events.at(-1).event);
   const kind={valid:"serve_legal",fault:"serve_fault",let:"serve_let"}[s.kind]??"unresolved_end";
   add({kind,t:s.readyAt,ballId},s.readyAt);m.consume(events.at(-1).event);
  }
  const d=legacy.decision,state=m.snapshot();
  if(d&&state.phase==="rally"&&d.readyAt>=state.serveAt){
   add({kind:"terminal",t:d.readyAt,winnerSide:d.winnerSide,ballId:state.ballId,reason:d.kind??"legacy-optical",proof:[d.reason??"legacy referee"]},d.readyAt);m.consume(events.at(-1).event);
  }
 }
 for(const s of legacy.serveLog??[])annotations.push({t:s.prep,readyAt:s.readyAt,kind:"serve",side:s.side,detail:s.kind,attempt:s.attempt});
 for(const e of legacy.events??[])annotations.push({t:e.t,readyAt:e.confirmedAt,kind:e.type,side:e.side});
 if(legacy.decision)annotations.push({t:legacy.decision.t,readyAt:legacy.decision.readyAt,kind:"optical-terminal",side:legacy.decision.winnerSide,detail:legacy.decision.reason});
 annotations.sort((a,b)=>a.readyAt-b.readyAt);
 return {tracked,events,annotations,legacy,stereo,initial,contextual,fused,netCandidates,netReversalCandidates,racketContacts,playerMotion,gameContext};
}

function opticalStateAt(replay,t,{createMatchEngine,rallyPhase}){
 const confirmed=replay.annotations.filter(e=>e.readyAt<=t),visible=replay.tracked.filter(e=>e.t<=t),current=visible.at(-1)??null;
 const m=replay.initial?createMatchEngine(replay.initial):null;
 if(m)for(const e of replay.events)if(e.readyAt<=t)m.consume(e.event);
 const d=replay.legacy.decision,localDecision=d&&d.readyAt<=t?d:null;
 const localServe=confirmed.filter(e=>e.kind==="serve").at(-1)??null;
 const phase=localDecision?"local_end":localServe?(localServe.detail==="valid"?"rally":localServe.detail==="blank"?"unknown":"serve_review"):rallyPhase(replay.stereo,t)?"rally_observed":"unknown";
 return {state:m?.snapshot()??null,journal:m?.journal()??[],localDecision,localServe,phase,current,confirmed,observedCount:visible.filter(e=>e.observed).length,packets:visible.length,fused:(replay.fused??[]).filter(e=>e.readyAt<=t)};
}
function semanticControl(initial){
 const events=[],annotations=[],tracked=[];
 function add(kind,t,extra={}){
  events.push({readyAt:t,event:{id:"control-"+events.length,confirmed:true,t,kind,...extra}});
  annotations.push({t,readyAt:t,kind,side:extra.winnerSide??extra.fromSide??null,detail:"синтетическое событие, не оптический детектор"});
 }
 add("serve",1,{playerId:"A1",court:"right",ballId:"c1"});
 add("serve_fault",2,{ballId:"c1"});
 add("serve",4,{playerId:"A1",court:"right",ballId:"c2"});
 add("serve_let",5,{ballId:"c2"});
 add("serve",7,{playerId:"A1",court:"right",ballId:"c3"});
 add("serve_legal",8,{ballId:"c3"});
 add("terminal",11,{ballId:"c3",winnerSide:-1,reason:"control",proof:["synthetic"]});
 add("serve",16,{playerId:"A1",court:"left",ballId:"c4"});
 add("serve_legal",17,{ballId:"c4"});
 add("legal_return",18,{ballId:"c4",fromSide:1});
 add("terminal",20,{ballId:"c4",winnerSide:1,reason:"control",proof:["synthetic"]});
 return {initial,events,annotations,tracked,legacy:{decision:null},stereo:[]};
}
if(typeof module!=='undefined'&&module.exports)module.exports={fuseGameContext,detectPlayerMotion,detectRacketContacts,monoUpperHeight,detectNetReversalCandidates,detectNetLossCandidates,fuseOpticalGaps,trackOpticalFrames,makeOpticalReplay,opticalStateAt,semanticControl};
