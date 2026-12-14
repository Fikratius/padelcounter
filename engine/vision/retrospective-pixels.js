'use strict';
// Delayed pixel recovery, independent primary anchors; advisory only.
module.exports=(function retroModule(){
 const {ray,valid}=require('./ray-flight'),{triangulate}=require('./tracker'),{solve,physical,walls}=require('./glass-ray-fit'),{plan,fixedCamera}=require('./active-search'),{detect,response,kernel,positionAt,alternatives}=require('./temporal-pixel'),{associate}=require('./pixel-pair-association'),{fitWindow}=require('./fixed-lag');
 const R=.0325,G=9.81,eps=1e-8,norm=a=>Math.hypot(...a),dist=(a,b)=>norm(a.map((x,i)=>x-b[i]));
 const surfaces=[...walls.map(w=>({...w,kind:'glass'})),{id:'floor',axis:2,p:R,kind:'floor',sign:1},{id:'net_positive',axis:1,p:10+R,kind:'net',sign:1},{id:'net_negative',axis:1,p:10-R,kind:'net',sign:-1}];
 function at(h,t){const d=t-h.t,v=h.f.velocity[+(h.kink&&d>0)];return h.f.position.map((x,i)=>x+v[i]*d-(i===2?G*d*d/2:0));}
 function admissible(f){return f&&f.chi<=3&&f.peak<=5&&f.velocity.every(v=>norm(v)<=45)&&f.points.every(([x,y,z])=>x>=-.04&&x<=10.04&&y>=-.04&&y<=20.04&&z>=0&&z<=7);}
 function impactOK(f,w){if(w.kind==='glass')return physical(f,w);const [a,b]=f.velocity,ratio=-b[w.axis]/a[w.axis];if(!(ratio>=.08&&ratio<=1.05))return false;if(w.kind==='floor')return a[2]<-1&&b[2]>.5&&Math.abs(a[0]-b[0])<=4&&Math.abs(a[1]-b[1])<=4;return a[1]*w.sign<-1&&b[1]*w.sign>.1&&f.position[2]>=R&&f.position[2]<=.88+R;}
 function primary(f,models){
  const rs=f.rayEvidence??[];if(rs.length!==2||rs[0].side!==rs[1].side||!rs[0].side||rs[0].camera===rs[1].camera||rs.some(r=>!valid(r)||r.predicted||r.confirmed===false&&r.provenance!=='input_ray'||r.provenance&&r.provenance!=='input_ray'||(r.readyAt??f.t)>f.t+eps))return false;
  if(rs.some(r=>{const c=models.get(r.camera);return !c||r.side!==c.side||dist(c.origin,r.origin)>1e-6||!c.projectDirection(r.direction)||c.projectDirection(r.direction).some((v,i)=>v<0||v>=[1280,800][i]);}))return false;
  const q=triangulate(rs,{minAngle:.003,maxGap:.08,maxSigma:3});return !!q&&Math.sign(q.position[0])===rs[0].side;
 }
 function candidates(pre,post){
  const samples=[...pre,...post].flatMap((f,i)=>f.rayEvidence.map(r=>({t:f.t,r:ray(r),arc:+(i>=pre.length)}))),lo=pre.at(-1).t,hi=post[0].t,mid=(lo+hi)/2,penalty=4*Math.log(2*samples.length),out=[];
  const free=solve(samples,mid,null,false);if(admissible(free))out.push({f:free,t:mid,kink:false,kind:'flight',score:free.cost});
  const n=Math.ceil((hi-lo)/.01);
  for(let i=0;i<=n;i++){const t=lo+(hi-lo)*i/n;
   const generic=solve(samples,t);if(admissible(generic))out.push({f:generic,t,kink:true,kind:'interior',score:generic.cost+penalty+Math.log(2*samples.length)});
   for(const w of surfaces){const f=solve(samples,t,w);if(admissible(f)&&impactOK(f,w))out.push({f,t,kink:true,kind:w.kind,surface:w.id,score:f.cost+penalty});}
  }
  out.sort((a,b)=>a.score-b.score);const kept=[];
  for(const h of out){if(h.score>out[0].score+12)break;if(kept.some(q=>q.kind===h.kind&&q.surface===h.surface&&Math.abs(q.t-h.t)<.025&&dist(at(q,mid),at(h,mid))<.12))continue;kept.push(h);if(kept.length>=8)break;}
  return kept;
 }
 function recover({frames,models,calibration,pixelBatches,baseRows=frames,lag=.5,anchorCount=6,minGap=.08,budget=384}){
  if(!(lag>=.2&&lag<=.5&&minGap>=.06&&minGap<lag&&Number.isInteger(anchorCount)&&anchorCount>=4&&anchorCount<=8))throw Error('invalid retrospective limits');
  if(models.size!==4||[...models.values()].some(c=>!fixedCamera(c,calibration))||new Set([...models.values()].map(c=>fixedCamera(c,calibration).id)).size!==4)throw Error('requires original four cameras');
  if(frames.some((f,i)=>!Number.isFinite(f.t)||(i&&f.t<=frames[i-1].t)))throw Error('invalid clock');
  const revisions=[],contacts=[],windows=[],used=new Set(),base=new Map(baseRows.map(f=>[f.t,f])),stats={attempted:0,fit:0,searched:0,proposals:0,paired:0,recovered:0,reexamined:0,reused:0,rejected:0},k=kernel();
  // Offline bounded lookback over supplied tiles; only previously available
  // rays and complete pixel batches may participate. Never mutate causal rows.
  const batches=pixelBatches.filter(b=>Array.isArray(b.frames)&&b.frames.length>=3&&b.frames.length<=15).slice().sort((a,b)=>a.frames[0].t-b.frames[0].t);
  const lower=t=>{let a=0,b=batches.length;while(a<b){const m=(a+b)>>1;if(batches[m].frames[0].t<t)a=m+1;else b=m;}return a;};
  let streak=[],pre=null;
  for(let fi=0;fi<frames.length;fi++){
   const f=frames[fi];
   if(!primary(f,models)){if(streak.length>=anchorCount)pre=streak.slice(-anchorCount);streak=[];if(pre&&f.t-pre[0].t>lag+eps)pre=null;continue;}
   if(streak.length&&f.t-streak.at(-1).t>.05)streak=[];
   streak.push(f);if(streak.length>anchorCount)streak.shift();
   if(!pre||streak.length<anchorCount)continue;
   const post=streak.slice(),before=pre;pre=null;
   const lo=before.at(-1).t,hi=post[0].t,readyAt=f.t;
   if(readyAt-before[0].t>lag+eps||hi-lo<minGap||[...before,...post].some(r=>r.rayEvidence[0].side!==post[0].rayEvidence[0].side))continue;
   const left=fi;let start=left;while(start>0&&frames[start-1].t>=before[0].t-eps)start--;
   const interval=frames.slice(start,fi+1);if(interval.some((r,i)=>i&&r.t-interval[i-1].t>.05+eps))continue;
   stats.attempted++;
   const hs=candidates(before,post),journal={from:lo,to:hi,readyAt,models:hs.map(h=>({kind:h.kind,t:h.t,score:h.score})),recovered:0,supported:0,status:hs.length?'searched':'no_fit'};windows.push(journal);if(!hs.length)continue;stats.fit++;
   const pending=new Map(),add=new Map(),support=new Map(),known=t=>(base.get(t)?.rayEvidence??[]).filter(r=>(r.readyAt??t)<=readyAt+eps);
   for(let bi=lower(readyAt-lag-.15);bi<batches.length&&batches[bi].frames[0].t<hi;bi++){
    const b=batches[bi],cam=models.get(b.camera);if(!cam||cam.side!==post[0].rayEvidence[0].side||!(b.noise>0))continue;
    const fs=b.frames.filter(x=>x.t>lo+eps&&x.t<hi-eps);if(fs.length<3||fs.length>15||b.frames.at(-1).t>readyAt+eps||readyAt-fs[0].t>lag+eps)continue;
    // Previously detected weak pixels may be re-examined, but must not be published twice.
    if(fs.every(x=>known(x.t).some(r=>r.camera===cam.id&&(r.provenance===undefined||r.provenance==='input_ray'))))continue;
    const paths=hs.map(h=>{const points=fs.map(x=>at(h,x.t)),C=t=>{const s=h.f.positionSigma(t,+(h.kink&&t>h.t));return Array.from({length:3},(_,i)=>Array.from({length:3},(_,j)=>i===j?s*s:0));};return {points,start:points[0],end:points.at(-1),startCov:C(fs[0].t),endCov:C(fs.at(-1).t),weight:Math.exp(-(h.score-hs[0].score)/2),mode:h.kind};});
    const ap=plan(cam,calibration,paths,[],{...b,frames:fs},{budget});if(!ap.proposals.length)continue;
    stats.searched++;stats.proposals+=ap.proposals.length;
    const opt={noise:b.noise,threshold:6.5,margin:1,minSupport:3},hit=detect(ap.frames,ap.proposals,opt),alts=alternatives(ap.frames,ap.proposals,opt);
    if(!hit||!alts.length){stats.rejected++;continue;}
    const key=ap.frames[0].t+'/'+ap.frames.at(-1).t,list=pending.get(key)??[];list.push({batch:{...b,frames:ap.frames},cam,hit,alts});pending.set(key,list);
   }
   for(const list of pending.values()){
    // Two independently supported camera paths, not a second invented ray.
    if(list.length!==2||list[0].cam.id===list[1].cam.id)continue;
    const q=associate(list[0],list[1],{margin:1});if(q.status!=='paired')continue;stats.paired++;
    for(let j=0;j<2;j++){const {batch:b,cam}=list[j],hit=q.hits[j];
     for(const [i,x] of b.frames.entries()){
      const [u,v]=positionAt(hit.p,x,i,b.frames[0].t),z=response(x,u,v,k,b.noise),key=x.t+'/'+cam.id;
      if(!(z>=2.5)||known(x.t).some(r=>r.side!==cam.side))continue;
      const r={...cam.ray(u+b.roi[0],v+b.roi[1]),angularSigma:Math.max(1.5,Math.sqrt(b.frames.length)*.75)/Math.min(cam.fx,cam.fy),t:x.t,readyAt,provenance:'retrospective_pixel_supported',pixelResponse:z,windowScore:hit.score,confirmed:false,identityCertified:false,scoreEligible:false};
      if(!valid(r))continue;
      const ss=support.get(x.t)??[];
      if(ss.some(q=>q.camera===r.camera))continue;
      ss.push(r);support.set(x.t,ss);stats.reexamined++;journal.supported++;
      if(used.has(key)||known(x.t).some(q=>q.camera===cam.id)){stats.reused++;continue;}
      const a=add.get(x.t)??[];a.push(r);add.set(x.t,a);
     }
    }
   }
   for(const [t,rs] of add)for(const r of rs){const key=t+'/'+r.camera;if(used.has(key))continue;used.add(key);revisions.push(r);journal.recovered++;stats.recovered++;}
   // Refit once: primary rays plus recovered pixel measurements. The latter
   // were selected using the model, not independent referee confirmation.
   if(journal.supported){
    const rows=interval.map(x=>{const raw=(x.rayEvidence??[]).filter(r=>!r.predicted&&(r.provenance===undefined||r.provenance==='input_ray')&&(r.readyAt??x.t)<=readyAt+eps),extra=(support.get(x.t)??[]).filter(r=>!raw.some(q=>q.camera===r.camera));return {t:x.t,readyAt:extra.length?readyAt:x.t,rayEvidence:[...raw,...extra]};});
    if(rows.every(x=>x.rayEvidence.length<=2)){
     const refined=fitWindow(rows,lo,hi,{step:.01,maxSigma:.25});journal.refit=refined.status;
     const c=refined.contact;if(c){
      const pairs=[...support].filter(([t,rs])=>rs.length===2&&new Set(rs.map(r=>r.camera)).size===2&&Math.abs(t-c.t)<=.06);
      if(pairs.some(([t])=>t<c.t)&&pairs.some(([t])=>t>c.t))contacts.push({...c,readyAt,confirmed:false,scoreEligible:false,identityCertified:false,source:'retrospective_pixel_refit',nearbyPairedFrames:pairs.length});
     }
    }
   }
   journal.status=journal.recovered?'recovered':journal.supported?'reexamined':'no_pixel_support';
  }
  return {revisions,contacts,windows,stats,confirmed:false,scoreEligible:false};
 }
 return {recover,candidates};
})();
