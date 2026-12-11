
/* Real 30 Hz annotations are data; projected pixels and judgments are hypotheses. */

function solve6(M,B){
 const a=M.map((r,i)=>[...r,B[i]]);
 for(let j=0;j<6;j++){
  let q=j;
  for(let i=j+1;i<6;i++)if(Math.abs(a[i][j])>Math.abs(a[q][j]))q=i;
  if(Math.abs(a[q][j])<1e-8)return null;
  [a[j],a[q]]=[a[q],a[j]];
  for(let i=j+1;i<6;i++){const f=a[i][j]/a[j][j];for(let k=j;k<=6;k++)a[i][k]-=f*a[j][k];}
 }
 const x=new Array(6);
 for(let i=5;i>=0;i--){let b=a[i][6];for(let j=i+1;j<6;j++)b-=a[i][j]*x[j];x[i]=b/a[i][i];}
 return x;
}
const realFitVariants=[{radius:4,gravity:9.81},{radius:5,gravity:9.81},{radius:6,gravity:9.81}];
function realPhysicsBall(data,rays,v){
 const n=rays.length,h=new Float32Array(n).fill(NaN),quality=new Float32Array(n).fill(NaN),r=v.radius;
 const section=data.frames.map(x=>x.at(-1)), S=modelCenter;
 for(let i=r;i<n-r;i++){
  if(!rays[i]||section[i-r]!==section[i+r])continue;
  const M=Array.from({length:6},()=>Array(6).fill(0)),B=Array(6).fill(0),eq=[];
  let invalid=false;
  for(let k=i-r;k<=i+r;k++){
   const h=rays[k];if(!h||section[k]!==section[i]){invalid=true;break;}
   const t=(k-i)/(data.fps/r),tsec=(k-i)/data.fps,drop=.5*v.gravity*tsec*tsec;
   const x=h[0]*.01,y=h[1]*.01,dx=(S.x-x)/S.z,dy=(S.y-y)/S.z;
   eq.push([[1,t,0,0,-dx,-dx*t],x-dx*drop],[[0,0,1,t,-dy,-dy*t],y-dy*drop]);
  }
  if(invalid)continue;
  for(const [a,b] of eq)for(let j=0;j<6;j++){B[j]+=a[j]*b;for(let k=0;k<6;k++)M[j][k]+=a[j]*a[k];}
  const out=solve6(M,B);if(!out)continue;
  const span=plausibleWindow(rays[i]),z=out[4];
  if(!span||z<span[0]||z>span[1]||Math.abs(out[5]*data.fps/r)>28||Math.hypot(out[1],out[3])*data.fps/r>55)continue;
  let err=0,maxErr=0;for(const [a,b] of eq){const e=a.reduce((s,p,j)=>s+p*out[j],0)-b;err+=e*e;maxErr=Math.max(maxErr,Math.abs(e));}
  const rms=Math.sqrt(err/eq.length);if(rms>.055||maxErr>.13)continue;
  h[i]=z;quality[i]=rms;
 }
 // Reject isolated local fits and height/position jumps between adjacent estimates.
 const ok=new Float32Array(n).fill(NaN);
 for(let i=1;i<n-1;i++){
   if(!Number.isFinite(h[i-1]+h[i]+h[i+1]))continue;
   const a=rayBall(rays[i-1],h[i-1]),b=rayBall(rays[i],h[i]),c=rayBall(rays[i+1],h[i+1]);
   if(Math.hypot(b.x-a.x,b.y-a.y,b.z-a.z)>1.65||Math.hypot(c.x-b.x,c.y-b.y,c.z-b.z)>1.65)continue;
   ok[i]=h[i];
 }
 return ok;
}
let realPhysicsCache=null;
function realPhysics(){
 return realPhysicsCache??=realFitVariants.map(x=>realPhysicsBall(realData,floorRayCM,x));
}

let realAudit=null,realAuditToken=0;
function realWindows(data){
 const rows=data.frames,offset=2*data.ids.length+2,code=data.shotTypes.indexOf("serve")+1;
 if(code<1)return [];
 const marks=[];
 for(let i=0;i<rows.length;i++)if(rows[i][offset]===code && (i===0||rows[i-1][offset]!==code)){
  if(marks.length&&i-marks.at(-1)<12)continue; // group near duplicate labels, not inferred serve validity
  marks.push(i);
 }
 return marks.map((start,i)=>({n:i+1,start,end:marks[i+1]??rows.length,closed:i+1<marks.length}));
}
function auditRealWindow(win,data,rays,cam,peopleAt,hypotheses){
 const as=realFitVariants.map(()=>[]),hits=realFitVariants.map(()=>0);
 const src=data.frames;let labeled=0;
 const boundary=new Set();
 for(let i=win.start+1;i<win.end;i++)if(src[i].at(-1)!==src[i-1].at(-1)){
   for(let j=i-2;j<=i+2;j++)boundary.add(j);
 }
 for(let i=win.start;i<win.end;i++){
   const ray=rays[i],span=ray?plausibleWindow(ray):null,
         people=span&&!boundary.has(i)?peopleAt(i):[];
   if(ray)labeled++;
   for(let k=0;k<realFitVariants.length;k++){
     const h=hypotheses[k][i],observations=[];
     if(span&&people.length===4&&h>=span[0]&&h<=span[1]){
       const p=rayBall(ray,h);hits[k]++;
       for(const c of cam){
         const o=observe(c,p,people);
         if(o.ok)observations.push({id:c.id,u:Math.round(o.q.u*W*8)/8,v:Math.round(o.q.v*H*8)/8});
       }
     }
     as[k].push({t:(i-win.start)/data.fps,observations});
   }
 }
 const variants=as.map((frames,i)=>{
   const a=refereeObservationOnly(frames,cam);
   return {windowFrames:2*realFitVariants[i].radius+1,insideFrames:hits[i],twoViewFrames:a.twoViewFrames,hints:a.hints.length,floorCandidates:a.events.filter(e=>e.type==="floor").length,glassCandidates:a.events.filter(e=>e.type==="glass").length,decision:a.decision,reason:a.abstention};
 });
 const found=variants.filter(x=>x.decision),d=found[0]?.decision;
 const same=found.length===variants.length&&found.every(x=>x.decision.winnerSide===d.winnerSide&&Math.abs(x.decision.t-d.t)<=.10);
 const bestStereo=Math.max(0,...variants.map(v=>v.twoViewFrames));
 // Agreement of artificial fixed-height models is never a confirmed match point.
 const status=!win.closed?"incomplete":same?"consensus":found.length?"sensitive":bestStereo<8?"noStereo":"noDecision";
 return {...win,labeled,bestStereo,status,candidateSide:status==="consensus"?d.winnerSide:null,variants};
}
const realStatuses={incomplete:"Нет следующей подачи",consensus:"Гипотезы согласны · не факт",sensitive:"Решение зависит от реконструкции",noStereo:"Мало стереокадров",noDecision:"Концовка не установлена"};
function newRealAudit(mnt){
 return {status:"running",mount:mnt,sourceFps:realRate,method:"Actual source rays and player annotations; three local gravity-constrained 3D hypotheses (9/11/13 contiguous frames), no clamping or upsampling; virtual 2D idealized pixel projections; unchanged observation-only referee. Local fits are not measured 3D: gaps and changing motion can hide contacts; simultaneous agreement is not a validated point. A window of time between annotated serves is not a verified point. No provisional prediction advances the score.",fitHypotheses:realFitVariants,realPixelDetectorRun:false,confirmedPoints:0,independentFinalScore:null,pointAccuracy:null,windows:[],counts:{incomplete:0,consensus:0,sensitive:0,noStereo:0,noDecision:0}};
}
function runRealAuditSync(mnt){
 const a=newRealAudit(mnt),c=makeCameras(mnt);
 for(const w of realWindows(realData)){
   const r=auditRealWindow(w,realData,floorRayCM,c,realPeople,realPhysics());
   a.windows.push(r);a.counts[r.status]++;
 }
 a.status="complete";return a;
}
function renderRealAudit(){
 const a=realAudit;
 if(!a||a.mount!==mount||a.status!=="complete")return;
 el("cameraScore").textContent="SWOOSH: счёт не подтверждён";
 el("cameraInfo").textContent=a.windows.length+" окон между метками подач, включая последнее незакрытое. Из реальной записи не подтверждено ни одного очка; точность не измерена.";
}
function runRealAuditUI(){
 if(key!=="real")return;
 const token=++realAuditToken, mnt=mount, a=newRealAudit(mnt), c=makeCameras(mnt), wins=realWindows(realData);
 realAudit=a;let i=0;
 el("realAuditRows").replaceChildren();
 el("realAuditOutput").textContent="Проверяю "+wins.length+" окон по записи…";
 function chunk(){
   if(token!==realAuditToken||mnt!==mount||key!=="real")return;
   const until=i+4;
   for(;i<wins.length&&i<until;i++){
     const r=auditRealWindow(wins[i],realData,floorRayCM,c,realPeople,realPhysics());
     a.windows.push(r);a.counts[r.status]++;
   }
   if(i<wins.length){
     el("realAuditOutput").textContent="Проверено "+i+" / "+wins.length+" окон…";
     requestAnimationFrame(chunk);return;
   }
   a.status="complete";
   const k=a.counts;
   el("realAuditOutput").textContent=a.windows.length+" окон · "+k.consensus+" согласованных гипотез · "+
     k.sensitive+" зависят от реконструкции · "+k.noStereo+" с нехваткой стерео · "+k.noDecision+" без решающего контакта · "+
     k.incomplete+" незакрытых. Подтверждённых очков: "+a.confirmedPoints+".";
   const rows=el("realAuditRows");
   for(const r of a.windows){
     const tr=document.createElement("tr"),th=document.createElement("th"),button=document.createElement("button");
     button.type="button";button.textContent=r.n+" · "+humanTime(r.start/realRate);
     button.addEventListener("click",()=>seek(r.start/realRate));th.append(button);tr.append(th);
     for(const x of [((r.end-r.start)/realRate).toFixed(1),r.labeled,r.bestStereo,realStatuses[r.status]+(r.candidateSide?" ("+(r.candidateSide===1?"П":"Л")+")":""),r.variants.map(v=>v.windowFrames+" к.: "+(v.decision?(v.decision.winnerSide===1?"П":"Л"):"—")).join(" · ")]){
        const td=document.createElement("td");td.textContent=x;tr.append(td);
     }
     rows.append(tr);
   }
   renderRealAudit();
 }
 requestAnimationFrame(chunk);
}

