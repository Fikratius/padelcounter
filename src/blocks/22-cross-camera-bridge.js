/* Diagnostic only: a continuous free-flight hypothesis spanning cameras.
   Does not add detections or award points. Calibration and G are inputs. */
function fitBridge20(rows,t0){
 const M=Array.from({length:6},()=>Array(7).fill(0));
 for(const o of rows){
  const c=o.cam, d=normaliseObservation(c,o),s=10*(o.t-t0);
  const k=Math.abs(d.x)>Math.abs(d.y)?'x':'y', j=k==='x'?'y':'x';
  for(const key of [j,'z']){
   const q=d[key]/d[k],a=[0,0,0,0,0,0],idx='xyz'.indexOf(key),p='xyz'.indexOf(k);
   a[idx]=1;a[idx+3]=s;a[p]=-q;a[p+3]=-q*s;
   const b=c.position[key]-q*c.position[k]+(key==='z'?.005*G*s*s:0);
   for(let i=0;i<6;i++)for(let j=0;j<7;j++)M[i][j]+=a[i]*(j<6?a[j]:b);
  }
 }
 for(let i=0;i<6;i++){
  let k=i;for(let j=i+1;j<6;j++)if(Math.abs(M[j][i])>Math.abs(M[k][i]))k=j;
  [M[i],M[k]]=[M[k],M[i]];const q=M[i][i];if(Math.abs(q)<1e-10)return null;
  for(let j=i;j<7;j++)M[i][j]/=q;
  for(let k=0;k<6;k++)if(k!==i){const q=M[k][i];for(let j=i;j<7;j++)M[k][j]-=q*M[i][j];}
 }
 const x=M.map(a=>a[6]);
 const p=t=>{const s=10*(t-t0);return V(x[0]+x[3]*s,x[1]+x[4]*s,x[2]+x[5]*s-.005*G*s*s);};
 if(rows.some(o=>{const q=p(o.t);return q.x*o.cam.s<-.025||Math.abs(q.x)>10.05||Math.abs(q.y)>5.04||q.z<R-.015||q.z>7;}))return null;
 const es=rows.map(o=>{const uv=project(o.cam,p(o.t));return uv?Math.hypot(uv.u*W-o.u,uv.v*H-o.v):Infinity;});
 const rmse=Math.sqrt(es.reduce((s,x)=>s+x*x,0)/rows.length);
 return {p,vx:x[3]*10,vy:x[4]*10,rmse,maxError:Math.max(...es)};
}
function bridge20(packets,cameras,{gap=.14}={}){
 const by=new Map(cameras.map(c=>[c.id,c]));
 const rows=packets.flatMap(f=>f.observations.filter(o=>by.has(o.id)&&Number.isFinite(o.u)&&Number.isFinite(o.v)).map(o=>({...o,t:f.t,cam:by.get(o.id)})));
 const runs=[];
 for(const a of rows.sort((a,b)=>a.t-b.t)){
  const r=runs.at(-1),delta=r?a.t-r.at(-1).t:Infinity;
  if(r&&a.id===r[0].id&&delta>0&&delta<=.061)r.push(a);
  else runs.push([a]);
 }
 const bridges=[];
 for(let i=1;i<runs.length;i++){
  const a=runs[i-1],b=runs[i],lo=a.at(-1).t,hi=b[0].t,dt=hi-lo,t0=(lo+hi)/2;
  if(a[0].cam.s===b[0].cam.s||dt<=0||dt>gap)continue;
  const res={from:a[0].id,to:b[0].id,lo,hi,ms:Math.round(1000*dt),nBefore:a.length,nAfter:b.length,fits:0,under:0,above:0,nearTape:0,trialCount:0,best:null};
  for(let n=3;n<=Math.min(a.length,7);n++)for(let m=3;m<=Math.min(b.length,7);m++){
   const pre=a.slice(-n),post=b.slice(0,m);
   if(pre.at(-1).t-pre[0].t<.025||post.at(-1).t-post[0].t<.025)continue;
   res.trialCount++;
   const f=fitBridge20(pre.concat(post),t0);
   if(!f||f.rmse>2.5||f.maxError>5||f.vx*b[0].cam.s<1||Math.abs(f.vx)>45||Math.abs(f.vy)>30)continue;
   const t=t0-f.p(t0).x/f.vx;if(t<lo-.015||t>hi+.015)continue;
   const p=f.p(t);if(Math.abs(p.y)>4.9||p.z<0||p.z>7)continue;
   const clear=p.z-R-(TAPE+.04*Math.min(1,Math.abs(p.y)/5));
   res.fits++;
   if(clear<-.06)res.under++;else if(clear>.06)res.above++;else res.nearTape++;
   const fit={pre:n,post:m,rmse:f.rmse,clearance:clear,z:p.z,y:p.y,t};
   if(!res.best||fit.rmse<res.best.rmse)res.best=fit;
  }
  res.status=!res.trialCount?'insufficient':!res.fits?'noContinuousFit':res.above===res.fits?'clearanceCompatible':res.under===res.fits?'underTapeFit':'ambiguousClearance';
  bridges.push(res);
 }
 return bridges;
}

(()=>{
 const el=id=>document.getElementById(id),d=JSON.parse(el('sw20Data').textContent);
 const cls={noContinuousFit:'Нет согласованной траектории',insufficient:'Недостаточно кадров',underTapeFit:'Сходится только ниже ленты',clearanceCompatible:'Совместим с перелётом',ambiguousClearance:'Недостаточная точность по высоте'};
 const ts=t=>String(Math.floor(t/60)).padStart(2,'0')+':'+(t%60).toFixed(2).padStart(5,'0');
 for(const q of d.trials.slice().sort((a,b)=>a.offset-b.offset)){
  const b=q.bridges[0],tr=document.createElement('tr'),o=document.createElement('option');
  const label=(q.offset>0?'+':'')+Math.round(q.offset*1000)+' мс';
  o.value=String(q.offset);o.textContent=label;el('sw20Offset').appendChild(o);
  for(const s of [label,b?b.from+' → '+b.to:'—',b?b.ms+' мс':'—',b?b.nBefore+' / '+b.nAfter:'—',b?cls[b.status]:'—',q.withoutPlayers.map(v=>cls[v.status]).join(' · ')||'—']){
    const td=document.createElement('td');td.textContent=s;tr.appendChild(td);
  }
  el('sw20Rows').appendChild(tr);
 }
 el('sw20Source').textContent='Нижняя оценка зазора в изображении между белой лентой и верхом мяча (с запасом на разметку): '+d.source.map(x=>x.camera+' ≥ '+Math.floor(x.margin)+' px, '+x.frames+' кадров').join(' · ')+'. Если мяч тогда дошёл до плоскости сетки, перелететь над лентой он не мог.';
 function show(){
  const q=d.trials.find(v=>v.offset===Number(el('sw20Offset').value));if(!q)return;
  const b=bridge20(q.frames,makeSwoosh11(.12))[0];
  el('sw20Result').textContent=b?b.from+' → '+b.to+' · '+ts(b.lo)+' → '+ts(b.hi)+' · '+b.ms+' мс · '+b.nBefore+' / '+b.nAfter+' кадров · '+cls[b.status]+' · совпало моделей: '+b.fits+' из '+b.trialCount+'. Автоматическое очко: нет.':'Нет пригодного стыка.';
 }
 el('sw20Offset').value=String(d.offset);
 el('sw20Offset').addEventListener('change',show);el('sw20Run').addEventListener('click',show);show();
})();
