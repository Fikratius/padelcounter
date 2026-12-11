/* One-camera net check for the test bench, not production scoring.
   A known camera and gravity provide depth hypotheses without inventing image hits.
   A single pixel, last-seen position or disappearance can never produce a candidate. */
function monoFit19(obs,c,t0,du=0,dv=0){
 const equations=[];
 for(let i=0;i<obs.length;i++){
  const o=obs[i],s=(o.t-t0)*10,g=.005*G*s*s;
  const d=normaliseObservation(c,{u:o.u+(i%2?du:-du),v:o.v+(i%2?dv:-dv)});
  const k=Math.abs(d.x)>Math.abs(d.y)?'x':'y', j=k==='x'?'y':'x';
  for(const key of [j,'z']){
   const q=d[key]/d[k],a=[0,0,0,0,0,0],idx='xyz'.indexOf(key),p='xyz'.indexOf(k);
   a[idx]=1;a[idx+3]=s;a[p]=-q;a[p+3]=-q*s;
   equations.push([a,key==='z'?g:0]);
  }
 }
 const M=Array.from({length:6},()=>Array(7).fill(0));
 for(const [a,b] of equations)for(let i=0;i<6;i++)for(let j=0;j<7;j++)M[i][j]+=a[i]*(j<6?a[j]:b);
 for(let i=0;i<6;i++){
  let k=i;for(let j=i+1;j<6;j++)if(Math.abs(M[j][i])>Math.abs(M[k][i]))k=j;
  [M[i],M[k]]=[M[k],M[i]];const q=M[i][i];if(Math.abs(q)<1e-12)return null;
  for(let j=i;j<7;j++)M[i][j]/=q;
  for(let k=0;k<6;k++)if(k!==i){const q=M[k][i];for(let j=i;j<7;j++)M[k][j]-=q*M[i][j];}
 }
 const x=M.map(a=>a[6]);
 const p=t=>{const s=10*(t-t0);return add(c.position,V(x[0]+x[3]*s,x[1]+x[4]*s,x[2]+x[5]*s-.005*G*s*s));};
 const err=Math.max(...obs.map(o=>{const uv=project(c,p(o.t));return uv?Math.hypot(uv.u*W-o.u,uv.v*H-o.v):Infinity;}));
 if(!Number.isFinite(err)||obs.some(o=>{const q=p(o.t);return q.x*c.s<R-.02||Math.abs(q.x)>10.05||Math.abs(q.y)>5.04||q.z<R-.015||q.z>5;}))return null;
 return {p,err,vx:x[3]*10,vy:x[4]*10,vz:t=>x[5]*10-G*(t-t0)};
}
function monoNet19(frames,cameras,{phase='unknown'}={}){
 const strong=[],stats={longest:0,pairs:0,nominal:0,unstable:0,opposite:0,phaseBlocked:0};
 for(const c of cameras){
  const maxstep=Math.min(.09,Math.max(.026,1.52*(frames[1]?.t-frames[0]?.t||.04)));
  const runs=[];let run=[];
  for(const f of frames){
   const h=f.observations.filter(o=>o.id===c.id&&Number.isFinite(o.u)&&Number.isFinite(o.v)&&o.u>=0&&o.u<=W&&o.v>=0&&o.v<=H);
   if(h.length!==1){if(run.length)runs.push(run);run=[];continue;}
   if(run.length&&f.t-run.at(-1).t>maxstep){runs.push(run);run=[];}
   run.push({t:f.t,u:h[0].u,v:h[0].v});
  }
  if(run.length)runs.push(run);
  for(const r of runs)stats.longest=Math.max(stats.longest,r.length);
  const windows=[];
  // Test both consecutive samples and short blind spots delimited by real observations.
  for(let k=0;k<runs.length;k++){
   const r=runs[k];for(let i=4;i<=r.length-4;i++)windows.push([r.slice(Math.max(0,i-8),i),r.slice(i,i+8)]);
   if(k+1<runs.length&&r.length>=4&&runs[k+1].length>=4&&runs[k+1][0].t-r.at(-1).t<=.09)
    windows.push([r.slice(-8),runs[k+1].slice(0,8)]);
  }
  for(const [pre,post] of windows){
   const lo=pre.at(-1).t,hi=post[0].t,t0=(lo+hi)/2,readyAt=post.at(-1).t;
   if(pre.at(-1).t-pre[0].t<.046||readyAt-hi<.046||readyAt-hi>.32)continue;
   stats.pairs++;
   function detect(du,dv){
    const a=monoFit19(pre,c,t0,du,dv),b=monoFit19(post,c,t0,du,dv);
    if(!a||!b||a.err>2||b.err>2||-c.s*a.vx<3||-c.s*a.vx>36||c.s*b.vx<.14||c.s*b.vx>6||
       Math.abs(b.vy)>6||Math.abs(a.vy)>30||b.vz(hi)>-.25) return null;
    const t=t0+(c.s*R-a.p(t0).x)/a.vx;
    if(t<lo-.013||t>hi+.008)return null;
    const ap=a.p(t),bp=b.p(t);
    const top=TAPE+.04*Math.min(1,Math.abs(ap.y)/5);
    if(Math.abs(ap.y)>4.65||ap.z<.18||ap.z>top+R-.035||
       Math.abs(bp.x-c.s*R)>.15||Math.hypot(bp.y-ap.y,bp.z-ap.z)>.15||
       b.p(readyAt).z>b.p(hi).z-.055)return null;
    const free=monoFit19([...pre,...post],c,t0,du,dv);
    if(free&&free.err<3)return null;
    return {t,x:ap.x,y:ap.y,z:ap.z};
   }
   const q=detect(0,0);if(!q)continue;stats.nominal++;
   const shifts=[[.25,0],[-.25,0],[0,.25],[0,-.25]];
   if(!shifts.every(([u,v])=>{const z=detect(u,v);return z&&Math.abs(z.t-q.t)<.03&&Math.hypot(z.y-q.y,z.z-q.z)<.18;})){stats.unstable++;continue;}
   if(frames.some(f=>f.t>=q.t&&f.t<=readyAt&&f.observations.some(o=>cameras.some(d=>d.id===o.id&&d.s===-c.s)))){stats.opposite++;continue;}
   if(phase!=='rally'){stats.phaseBlocked++;continue;}
   strong.push({kind:'net',method:'Одна камера: подлёт, перелом, падение',camera:c.id,winnerSide:-c.s,t:q.t,readyAt,reason:'Видимый перелом движения у сетки и падение на стороне удара',contact:q,pre:pre.length,post:post.length});
  }
 }
 strong.sort((a,b)=>a.t-b.t);
 const first=strong[0],conflict=first&&strong.some(x=>x.winnerSide!==first.winnerSide||Math.abs(x.t-first.t)>.12);
 return {decision:conflict?null:first??null,conflict:!!conflict,stats};
}
function judgeSwoosh19(frames,cameras,{phase='unknown',enabled=false}={}){
 const base=judgeSwoosh11(frames,cameras),mono=monoNet19(frames,cameras,{phase});
 if(!enabled||base.decision||!mono.decision)return {...base,mono};
 const {decision}=mono;
 return {...base,mono,decision,abstention:null,events:[...base.events,{type:'net',side:-decision.winnerSide,t:decision.t,confirmedAt:decision.readyAt}].sort((a,b)=>a.t-b.t)};
}
const syntheticNet19 = (spec,noise=0,yy=.27,zz=.71,rv=2.4)=>{
 const cams=makeSwoosh11(.12);const c=cams.find(c=>c.id==='Л2');
 const frames=[],T=.26;
 for(let i=0;i<60;i++){
  const t=i/120,k=t-T;let p;
  if(spec==='stationary')p=V(-.36,.45,.52);
  else if(spec==='floor')p=V(-.72-1*k,.45+.6*k,R+Math.abs(k)*2-.5*G*k*k);
  else if(spec==='lob')p=V(7*k,.45+.6*k,1.24+.14*k-.5*G*k*k);
  else {
   const x=k<0?-R+7*k:-R-rv*k, y=k<0?yy-.3*k:yy+.6*k;
   p=V(x,y,zz+(k<0?.75:-1.85)*k-.5*G*k*k);
  }
  const obs=observe(c,p,[]);
  const o=obs.ok&&!(spec==='occlusion'&&t>=T)?[{id:c.id,u:obs.q.u*W+Math.sin(i*2.7)*noise,v:obs.q.v*H+Math.cos(i*1.6)*noise}]:[];
  if(spec==='opposite'&&t>=T+.02&&t<=T+.13)o.push({id:'П1',u:510,v:440});
  frames.push({t,observations:o});
 }
 return judgeSwoosh19(frames,cams,{phase:spec==='serve'?'serve':'rally',enabled:true});
};

(()=>{
 const el=id=>document.getElementById(id), d=JSON.parse(el('sw19Data').textContent);
 const by=(a,k)=>a.find(x=>x.offset===k);
 const fmt=t=>String(Math.floor(t/60)).padStart(2,'0')+':'+(t%60).toFixed(2).padStart(5,'0');
 el('sw19Count').textContent='Прогон PadelVic: '+d.results.length+' отрезков, прежнее начисление сохранено (№2); ни одного нового очка по одной камере.';
 function show(){
  const q=d.focus.find(r=>r.id===Number(el('sw19Case').value));
  const z=by(q.variants,Number(el('sw19Delta').value));if(!z)return;
  el('sw19Text').textContent='Кадры с мячом: '+z.any+' → '+z.fixed.any+' после восстановления части координат игроков; сразу в двух камерах: '+z.fixed.both+'. '+(z.fixed.decision?'Сетка подтверждена в контрольном режиме.':'Без решения: нет надёжной цепочки по одной камере.');
  el('sw19Geo').textContent='При проверке без игроков хотя бы одна камера геометрически могла видеть '+z.optAny+' из '+z.source+' восстановленных положений мяча. Это верхняя оценка, не фактические наблюдения.';
  const tb=el('sw19Frames');tb.replaceChildren();
  const M=new Map(z.hits.map(x=>[x.t,x.cam.join(', ')])),N=new Map(z.fixed.hits.map(x=>[x.t,x.cam.join(', ')]));
  for(const t of [...new Set([...M.keys(),...N.keys()])].sort((a,b)=>a-b)){
   const tr=document.createElement('tr');for(const text of [fmt(t),M.get(t)??'—',N.get(t)??'—']){const td=document.createElement('td');td.textContent=text;tr.appendChild(td);}tb.appendChild(tr);
  }
 }
 function select(){
  const r=d.focus.find(r=>r.id===Number(el('sw19Case').value))??d.focus[0];
  const ctl=el('sw19Delta');ctl.replaceChildren();
  for(const p of r.variants.slice().sort((a,b)=>a.offset-b.offset)){
   const o=document.createElement('option');o.value=String(p.offset);o.textContent=(p.offset>0?'+':'')+Math.round(p.offset*1000)+' мс'+(p.offset===r.offset?' · исходное сопоставление':'');ctl.appendChild(o);
  }
  ctl.value=String(r.offset);show();
 }
 el('sw19Case').value='12';
 el('sw19Case').addEventListener('change',select);el('sw19Delta').addEventListener('change',show);select();
 el('sw19Run').addEventListener('click',()=>{
  let hit=0,passed=0;
  for(const a of d.controls){
   const q=syntheticNet19(a.kind,a.noise),isNet=q.decision?.winnerSide===1;
   if(isNet)hit++;if(isNet===(a.kind==='net'))passed++;
  }
  el('sw19Test').textContent='Пройдено '+passed+'/'+d.controls.length+' · сетка начислена в '+hit+' положительных сценах · отрицательные: подача, исчезновение, отскок, свеча, неподвижный и мяч на другой половине.';
 });
})();
