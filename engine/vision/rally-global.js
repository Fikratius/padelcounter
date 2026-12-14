'use strict';
// Bounded research optimizer: continuous arcs conditioned on candidate event histories. Never score.
module.exports=(function globalModule(){
 const {valid,ray}=require('./ray-flight'),{camerasForMount,profile,project}=require('./observability'),{glassZone}=require('./glass-ray-fit');
 const G=9.81,R=.0325,eps=1e-8,dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),sub=(a,b)=>a.map((x,i)=>x-b[i]),norm=a=>Math.hypot(...a),finite3=a=>Array.isArray(a)&&a.length===3&&a.every(Number.isFinite),vec=v=>Array.isArray(v)?v:[v?.x,v?.y,v?.z],clamp=(v,l,h)=>Math.max(l,Math.min(h,v)),side=s=>s===1||s===-1;
 function cameraMap(cameras,cal,fixed){
  if(cal?.width!==profile.width||cal?.height!==profile.height||cal?.hfov!==profile.hfov||cal?.vfov!==profile.vfov||!Array.isArray(cameras)||cameras.length!==4)return null;
  const m=new Map(),seen=new Set();
  for(const c of cameras){
   const f=fixed.find(k=>k.side===c.s&&[[vec(c.position),k.o],[vec(c.forward),k.f],[vec(c.right),k.r]].every(([a,b])=>finite3(a)&&norm(sub(a,b))<1e-6));
   if(!f||typeof c.id!=='string'||!c.id||seen.has(f.id)||m.has(c.id))return null;
   m.set(c.id,f);seen.add(f.id);
  }return m;
 }
 function solve(A,b){
  const n=b.length,M=A.map((r,i)=>[...r,b[i]]),scale=Math.max(...A.map((r,i)=>Math.abs(r[i])));
  if(!(scale>0))return null;
  for(let k=0;k<n;k++){let j=k;for(let i=k+1;i<n;i++)if(Math.abs(M[i][k])>Math.abs(M[j][k]))j=i;
   if(Math.abs(M[j][k])<scale*1e-12)return null;[M[k],M[j]]=[M[j],M[k]];const q=M[k][k];for(let i=k;i<=n;i++)M[k][i]/=q;
   for(let i=0;i<n;i++)if(i!==k){const f=M[i][k];for(let j=k;j<=n;j++)M[i][j]-=f*M[k][j];}
  }const x=M.map(r=>r[n]);return x.every(Number.isFinite)?x:null;
 }
 function surface(e){
  if(e.kind==='ground')return {axis:2,p:R,sign:1};
  if(e.kind==='net_ball')return {axis:1,p:10+(side(e.side)?e.side:Math.sign(e.xyz[1]-10)||1)*R,sign:side(e.side)?e.side:Math.sign(e.xyz[1]-10)||1};
  if(e.kind==='wall'||e.kind==='fence'){
   return [{axis:0,p:R,sign:1},{axis:0,p:10-R,sign:-1},{axis:1,p:R,sign:1},{axis:1,p:20-R,sign:-1}].sort((a,b)=>Math.abs(e.xyz[a.axis]-a.p)-Math.abs(e.xyz[b.axis]-b.p))[0];
  }
  if(e.kind==='cross_net')return {axis:1,p:10,sign:e.side};
  return null;
 }
 function observedContext(list,at,asOf){
  return list.filter(r=>r.observed===true&&Number.isFinite(r.t)&&Number.isFinite(r.readyAt)&&r.readyAt>=r.t&&r.readyAt<=asOf+eps&&Math.abs(r.t-at)<=.025&&finite3(r.xyz)&&r.sigma>0&&r.sigma<=.25);
 }
 function nearestContext(list,at,asOf){
  const by=new Map();for(const r of observedContext(list,at,asOf)){const k=r.playerId??r.id??'unknown';if(!by.has(k)||Math.abs(r.t-at)<Math.abs(by.get(k).t-at))by.set(k,r);}return [...by.values()];
 }
 function occluded(cam,p,people){
  const O=[cam.o[1]+5,cam.o[0]+10,cam.o[2]],d=sub(p,O);
  for(const q of people){const A=d[0]**2+d[1]**2;if(A<eps)continue;const a=[O[0]-q.xyz[0],O[1]-q.xyz[1]],u=clamp(-(a[0]*d[0]+a[1]*d[1])/A,0,1),h=O[2]+u*d[2];if(u>.02&&u<.98&&Math.hypot(a[0]+u*d[0],a[1]+u*d[1])<.28+q.sigma&&h>=q.xyz[2]&&h<=q.xyz[2]+(q.height??1.8))return true;}
  return false;
 }
 function gather(rows,retro,map,asOf){
  const records=new Map(),ambiguous=new Set();
  const insert=(raw,t,ready,revision=false)=>{
   const cam=map.get(raw.camera);
   if(!cam||!valid(raw)||raw.predicted||raw.provenance==='prediction'||raw.side!==cam.side||norm(sub(raw.origin,cam.o))>1e-6||!Number.isFinite(ready)||ready<t-eps||ready>asOf+eps)return;
   const source=raw.provenance??'input_ray';
   if(!['input_ray','temporal_pixel_supported','retrospective_pixel_supported'].includes(source)||source!=='input_ray'&&(!(raw.pixelResponse>=2)||raw.confirmed!==false))return;
   const k=t+'/'+raw.camera,old=records.get(k);
   if(old){if(old.source==='input_ray'&&source==='input_ray'&&norm(sub(ray(raw).direction,old.r.direction))>1e-5)ambiguous.add(k);if(old.source==='input_ray'||source!=='input_ray')return;}
   records.set(k,{t,ready,source,cam,camera:raw.camera,r:ray(raw)});
  };
  for(const f of rows)for(const r of f.rayEvidence??[])insert(r,f.t,r.readyAt??f.readyAt??f.t);
  for(const r of retro??[])insert(r,r.t,r.readyAt,true);
  for(const k of ambiguous)records.delete(k);
  return {samples:[...records.values()].sort((a,b)=>a.t-b.t||a.camera.localeCompare(b.camera)),ambiguous:ambiguous.size};
 }
 function fit(h,samples,frames,map,rackets,players,asOf,{maxKnots,maxDuration}){
  const t0=samples[0].t,t1=samples.at(-1).t,span=t1-t0;
  if(span>maxDuration||span<.06)return null;
  const events=h.events.filter(e=>e.t>=t0-eps&&e.t<=t1+eps);
  if(events.length!==h.events.length)return null;
  const knots=events.filter(e=>e.kind!=='cross_net'&&e.t>t0+.012&&e.t<t1-.012);
  if(knots.length>maxKnots||knots.some((e,i)=>i&&e.t-knots[i-1].t<.025))return null;
  const n=3*(2+knots.length),base=t=>[0,0,-.5*G*(t-t0)**2];
  // Continuous piecewise ballistic position: p0 + v0*t + sum(deltaV*max(0,t-k)).
  const coeff=t=>[1,t-t0,...knots.map(e=>Math.max(0,t-e.t))];
  const H=t=>{const c=coeff(t);return Array.from({length:3},(_,j)=>Array.from({length:n},(_,i)=>i%3===j?c[Math.floor(i/3)]:0));};
  const pos=(x,t)=>base(t).map((v,j)=>v+dot(H(t)[j],x));
  const vel=(x,t,after)=>[0,0,-G*(t-t0)].map((v,j)=>v+x[3+j]+knots.reduce((a,e,i)=>a+(t>e.t+eps||after&&Math.abs(t-e.t)<=eps?x[(i+2)*3+j]:0),0));
  let x=null;
  for(let it=0;it<3;it++){
   const A=Array.from({length:n},()=>Array(n).fill(0)),B=Array(n).fill(0);
   const add=(a,b,w)=>{for(let i=0;i<n;i++)if(a[i]){B[i]+=w*a[i]*b;for(let j=0;j<n;j++)if(a[j])A[i][j]+=w*a[i]*a[j];}};
   for(const s of samples){
    const d=s.r.direction,O=s.r.origin,P=H(s.t),offset=base(s.t),delta=x?sub(pos(x,s.t),O):null,depth=delta?dot(delta,d):5;
    if(depth<=.045)return null;
    // Model-selected temporal rays have larger uncertainty and lower weight.
    const sigma=Math.max(.006,depth*s.r.angularSigma)*(s.source==='input_ray'?1:1.75);
    const residual=delta?norm(delta.map((v,i)=>v-depth*d[i]))/sigma:0;
    const w=Math.min(1,3/Math.max(3,residual))/sigma**2;
    for(let k=0;k<3;k++){const a=d.map((v,j)=>+(k===j)-d[k]*v),r=Array.from({length:n},(_,i)=>a.reduce((s,v,j)=>s+v*P[j][i],0));add(r,dot(a,sub(O,offset)),w);}
   }
   for(const e of events){const w=surface(e);if(w)add(H(e.t)[w.axis],w.p-base(e.t)[w.axis],1/.035**2);
    if(e.kind==='racket'){
     const near=nearestContext(rackets,e.t,asOf).filter(q=>(!side(q.side)||q.side===e.side)&&norm(sub(q.xyz,e.xyz))<=.35).sort((a,b)=>norm(sub(a.xyz,e.xyz))-norm(sub(b.xyz,e.xyz)));
     if(near.length===1){const q=near[0],M=H(e.t),off=base(e.t);for(let j=0;j<3;j++)add(M[j],q.xyz[j]-off[j],1/(q.sigma**2+.18**2));}
    }
   }
   // Only regularize impulses mildly; no fabricated measured positions.
   for(let i=6;i<n;i++){const a=Array(n).fill(0);a[i]=1;add(a,0,1/30**2);}
   x=solve(A,B);if(!x)return null;
  }
  let rayCost=0,rayPeak=0,inconsistent=0,geometryCost=0,contextCost=0,visibilityCost=0,visibilitySamples=0,contextSamples=0,rayOutside=0;
  const huber=z=>z<=3?z*z:6*z-9;
  for(const s of samples){const p=pos(x,s.t),delta=sub(p,s.r.origin),depth=dot(delta,s.r.direction);if(depth<=.045)return null;
   const sigma=Math.max(.006,depth*s.r.angularSigma)*(s.source==='input_ray'?1:1.75),z=norm(delta.map((v,i)=>v-depth*s.r.direction[i]))/sigma;
   rayCost+=huber(z);rayPeak=Math.max(rayPeak,z);inconsistent+=+(z>5);
   const g=project(s.cam,p);if(!g.inFrame||g.tape||Math.sign(p[1]-10)!==s.cam.side)rayOutside++;
  }
  // Reject large unexplained residuals rather than reward a short history.
  if(inconsistent>Math.max(1,.12*samples.length)||rayOutside>Math.max(1,.05*samples.length))return null;
  const checkpoints=[...new Set([...samples.map(s=>s.t),...events.map(e=>e.t),...Array.from({length:Math.ceil(span/.025)+1},(_,i)=>Math.min(t1,t0+i*.025))])].sort((a,b)=>a-b);
  for(const t of checkpoints){const [a,b,z]=pos(x,t);if(a<-.05||a>10.05||b<-.05||b>20.05||z<-.035||z>7||norm(vel(x,t,false))>45||norm(vel(x,t,true))>45)return null;}
  for(const e of events){
   const p=pos(x,e.t),a=vel(x,e.t,false),b=vel(x,e.t,true),w=surface(e);
   if(!['cross_net','net_ball'].includes(e.kind)&&Math.abs(p[1]-10)>.12&&Math.sign(p[1]-10)!==e.side)return null;
   if(w){const err=Math.abs(p[w.axis]-w.p);if(err>.12)return null;geometryCost+=huber(err/.035);}
   if(e.kind==='cross_net'){
    if(p[2]<.88+R||b[1]*e.side<=.2)return null;continue;
   }
   // Endpoints lack two-sided velocity evidence; retain ambiguity, not a
   // certified impact. Interior knots must match the specified physics.
   if(w&&e.kind!=='cross_net'&&knots.includes(e)){
    const before=a[w.axis]*w.sign,after=b[w.axis]*w.sign;
    if(before>-.3||after<.05)return null;
    const ratio=-after/before;if(ratio>1.2)return null;
    if(e.kind==='wall'&&!glassZone(p,w))return null;
    if(e.kind==='net_ball'&&(p[2]<R||p[2]>.88+R+.04))return null;
    geometryCost+=huber(Math.max(0,ratio-1)/.2);
    for(let j=0;j<3;j++)if(j!==w.axis)geometryCost+=huber(Math.max(0,Math.abs(a[j]-b[j])-4)/2);
   }
   if(e.kind==='racket'){
    const rr=nearestContext(rackets,e.t,asOf).filter(q=>!side(q.side)||q.side===e.side),pp=nearestContext(players,e.t,asOf).filter(q=>!side(q.side)||q.side===e.side);
    if(rr.length){const d=Math.min(...rr.map(q=>Math.max(0,norm(sub(p,q.xyz))-.18)/Math.max(.08,q.sigma)));if(d<=2||rr.length>=2&&rr.every(q=>q.sideCoverageComplete===true)){contextCost+=Math.min(16,huber(d));contextSamples++;}}
    if(pp.length){const d=Math.min(...pp.map(q=>Math.hypot(p[0]-q.xyz[0],p[1]-q.xyz[1])));if(d<=1.6||pp.length>=2&&pp.every(q=>q.sideCoverageComplete===true)){contextCost+=Math.min(9,huber(Math.max(0,d-1.6)/.35));contextSamples++;}}
    if(knots.includes(e)&&norm(sub(a,b))<1.5)return null;
   }
  }
  const by=new Map();for(const s of samples){const set=by.get(s.t)??new Set();set.add(s.camera);by.set(s.t,set);}
  // Missing detections are neutral unless caller explicitly reports a
  // healthy, searched and clear view. Player occlusion suppresses penalties.
  for(const f of frames){if(f.t<t0||f.t>t1||f.t>asOf||!f.cameraStatus)continue;const p=pos(x,f.t),people=nearestContext(players,f.t,asOf);
   for(const [id,c] of map){const q=f.cameraStatus[id];if(!q||q.healthy!==true||q.searched!==true||q.clear!==true||!Number.isFinite(q.readyAt)||q.readyAt<f.t||q.readyAt>asOf||by.get(f.t)?.has(id))continue;
    const g=project(c,p);if(c.side===Math.sign(p[1]-10)&&g.qualified&&!occluded(c,p,people)){visibilityCost+=.15;visibilitySamples++;}
   }
  }
  // Penalize extra physical degrees of freedom. Event detector scores are
  // not added: they were already used to construct the candidate histories.
  const complexity=3*knots.length*Math.log(Math.max(2,2*samples.length));
  const cost=rayCost+geometryCost+contextCost+visibilityCost+complexity;
  return {cost,components:{rayCost,geometryCost,contextCost,visibilityCost,complexity},rayPeak,inconsistent,contextSamples,visibilitySamples,events:events.map(e=>({...e,optimizedXYZ:pos(x,e.t),confirmed:false,scoreEligible:false})),trajectory:checkpoints.map(t=>({t,xyz:pos(x,t),observed:false,confirmed:false,scoreEligible:false})),knots:knots.length,conditionalWinner:h.terminal?.winnerSide??null,terminal:h.terminal,historyRank:h.rank,confirmed:false,scoreEligible:false};
 }
 function optimize({history,rows=[],retrospective=null,cameras=[],calibration=null,visibilityFrames=rows,racketContext=[],playerContext=[]},{asOf=Infinity,maxDuration=12,maxKnots=12,maxSamples=1800,maxHistories=32,mountSide=0,mountGap=.015,mountDepth=.06}={}){
  if(Number.isNaN(asOf)||!(maxDuration>=.2&&maxDuration<=30)||!Number.isInteger(maxKnots)||maxKnots<1||maxKnots>20||!Number.isInteger(maxSamples)||maxSamples<16||maxSamples>5000||!Number.isInteger(maxHistories)||maxHistories<1||maxHistories>64)throw Error('invalid global limits');
  const end=(status,extra={})=>({status,...extra,winnerSide:null,confirmed:false,scoreEligible:false,identityCertified:false,coverageComplete:false});
  const map=cameraMap(cameras,calibration,camerasForMount(mountSide,mountGap,mountDepth));if(!map)return end('geometry_mismatch');
  const {samples,ambiguous}=gather(rows,retrospective?.revisions,map,asOf);
  const candidates=history?.hypotheses??[];
  if(ambiguous)return end('ambiguous_primary_rays',{ambiguous});
  if(samples.length<12||new Set(samples.map(s=>s.camera)).size<2||new Set(samples.map(s=>s.t)).size<6||!candidates.length)return end('insufficient_support',{samples:samples.length});
  if(samples.length>maxSamples||candidates.length>maxHistories||samples.at(-1).t-samples[0].t>maxDuration)return end('budget_exceeded',{samples:samples.length,candidates:candidates.length});
  const result=[];
  for(const h of candidates){
   if(h.events.some(e=>e.readyAt>asOf+eps))continue;
   const f=fit(h,samples,visibilityFrames,map,racketContext,playerContext,asOf,{maxKnots,maxDuration});if(f)result.push(f);
  }
  result.sort((a,b)=>a.cost-b.cost||b.historyRank-a.historyRank);
  if(!result.length)return end('no_admissible_fit',{samples:samples.length,candidates:candidates.length});
  const plausible=result.filter(r=>r.cost<=result[0].cost+8);
  const outcomes=[...new Set(plausible.map(r=>r.conditionalWinner))],histories=[...new Set(plausible.map(r=>r.events.map(e=>e.kind+':'+e.side+':'+e.t.toFixed(3)).join('/')))];
  const readyAt=Math.max(...samples.map(s=>s.ready),...result.flatMap(r=>r.events.map(e=>e.readyAt)),...racketContext.concat(playerContext).filter(q=>q.observed===true&&Number.isFinite(q.readyAt)&&q.readyAt<=asOf).map(q=>q.readyAt),...visibilityFrames.flatMap(f=>Object.values(f.cameraStatus??{}).filter(q=>Number.isFinite(q.readyAt)&&q.readyAt<=asOf).map(q=>q.readyAt)));
  return end(outcomes.length>1||histories.length>1?'ambiguous':'conditional_fit',{plausibleHistories:histories.length,samples:samples.length,candidates:candidates.length,accepted:result.length,rejected:candidates.length-result.length,readyAt,plausibleOutcomes:outcomes,leadingOutcome:result[0].conditionalWinner,hypotheses:result.map(r=>({...r,readyAt,trajectory:r.trajectory.map(p=>({...p,readyAt})),events:r.events.map(e=>({...e,readyAt}))}))});
 }
 return {optimize};
})();
