/* One-camera low-net evidence. Never interpret a vanished point or a free
   extrapolation as an observation at the net. angularDiameter is measured
   from a complete ball outline in a calibrated frame, not inferred by rule. */
function ballEnvelope21(c,o,{poseError=.003,rayError=.003}={}){
 const D=o.angularDiameter,E=o.angularError;
 if(o.fullOutline!==true||!Number.isFinite(o.u)||!Number.isFinite(o.v)||o.u<0||o.u>W||o.v<0||o.v>H||
    !Number.isFinite(D)||!Number.isFinite(E)||E<=0||D-E<=.003||D+E>=1.35||E/D>.14)return null;
 const d=normaliseObservation(c,o);
 const xyz=[], dx=[];
 // Shared physical radius in the distance estimate and distance-to-contact.
 // Radius bounds are model inputs, not an estimate of size from these videos.
 for(const R0 of [.03175,.03385])for(const a of [D-E,D+E]){
  const dist=R0/Math.sin(a/2);
  if(dist<.049||dist>12)return null;
  const p=add(c.position,mul(d,dist)),unc=poseError+dist*rayError;
  xyz.push({p,unc});
  dx.push([c.s*p.x-R0-unc,c.s*p.x-R0+unc]);
 }
 const range=k=>[Math.min(...xyz.map(x=>x.p[k]-x.unc)),Math.max(...xyz.map(x=>x.p[k]+x.unc))];
 const signed=range('x').map(x=>x*c.s).sort((a,b)=>a-b);
 return {gap:[Math.min(...dx.map(x=>x[0])),Math.max(...dx.map(x=>x[1]))],signed,y:range('y'),z:range('z')};
}
function lowNet21(frames,cameras,{phase='unknown',calibrated=false}={}){
 const found=[],stats={observations:0,depth:0,noDepth:0,reach:0,notAtNet:0,tooHigh:0,phase:0,opposite:0,pending:0};
 if(!calibrated)return {decision:null,stats,status:'unchecked_calibration'};
 for(const c of cameras){
  let track=[];
  for(const f of frames){
   const h=f.observations.filter(o=>o.id===c.id);
   if(h.length!==1){track=[];continue;}
   stats.observations++;
   const p=ballEnvelope21(c,h[0]);
   if(!p){stats.noDepth++;track=[];continue;}
   stats.depth++;
   if(track.length&&f.t-track.at(-1).t>.055)track=[];
   track.push({...p,t:f.t});if(track.length>8)track.shift();
   if(track.length<3)continue;
   const a=track[0],b=track.at(-2),z=p.z,y=p.y,span=f.t-a.t;
   if(span<.032||a.signed[0]-p.signed[1]<.075||b.signed[0]-p.signed[1]<.011||
      (a.signed[0]-p.signed[1])/span>42)continue;
   if(p.gap[1]>0||p.gap[0]<-.035||p.signed[0]<.006){stats.notAtNet++;continue;}
   if(z[0]<.11||z[1]+.03385>=TAPE-.02){stats.tooHigh++;continue;}
   if(Math.min(...y.map(Math.abs))<.095&&y[0]*y[1]<=.095*.095||Math.max(...y.map(Math.abs))>4.7)continue;
   stats.reach++;
   const matchingEnd=frames.find(o=>o.t>=f.t+.069);
   if(!matchingEnd){stats.pending++;continue;}
   if(frames.some(o=>o.t>f.t&&o.t<=matchingEnd.t&&o.observations.some(x=>cameras.some(d=>d.id===x.id&&d.s===-c.s)))){stats.opposite++;continue;}
   if(phase!=='rally'){stats.phase++;continue;}
   found.push({kind:'net',method:'Одна камера: подтверждено достижение сетки ниже ленты',camera:c.id,winnerSide:-c.s,t:f.t,readyAt:matchingEnd.t,z,clearance:p.gap});
  }
 }
 const best=found.sort((a,b)=>a.t-b.t)[0],conflict=best&&found.some(x=>x.winnerSide!==best.winnerSide||Math.abs(x.t-best.t)>.10);
 return {decision:conflict?null:best??null,stats,status:conflict?'conflict':best?'contact':stats.phase?'unknown_phase':stats.opposite?'opposite_veto':stats.pending?'pending':stats.depth===0&&stats.noDepth?'missing_depth':'unverified_reach'};
}
function trialLow21(spec){
 const c=makeSwoosh11(.12).find(x=>x.id==='Л2'), cams=makeSwoosh11(.12), frames=[];
 const tEnd=.10, step=.01;
 for(let i=0;i<20;i++){
  const t=i*step, before=t<=tEnd+eps, hits=[];
  if(before&&!(spec==='occlusion'&&t>=.06-eps)){
   const dx=(spec==='short'?.18:.025)+4*(tEnd-t), z=(spec==='lob'?.96:.71)+.3*(tEnd-t);
   const p=V(-dx,.23+.12*(tEnd-t),z), uv=project(c,p);
   if(uv&&uv.u>=0&&uv.u<=1&&uv.v>=0&&uv.v<=1){
    const dist=Math.hypot(p.x-c.position.x,p.y-c.position.y,p.z-c.position.z);
    const o={id:c.id,u:uv.u*W,v:uv.v*H,angularDiameter:2*Math.asin(.033/dist),angularError:.003,fullOutline:true};
    if(spec==='noOutline')o.fullOutline=false; if(spec==='noDepth')delete o.angularDiameter;
    hits.push(o);
   }
  }
  if((spec==='opposite'||spec==='lob')&&i===14)hits.push({id:'П2',u:510,v:440});
  frames.push({t,observations:hits});
 }
 return {id:spec,frames,result:lowNet21(frames,cams,{calibrated:true,phase:spec==='serve'?'serve':'rally'})};
}

(()=>{
 const el=id=>document.getElementById(id),d=JSON.parse(el('sw21Data').textContent);
 const title={real:'№12 · 03:16 · реконструкция',net:'Контроль: удар в сетку, падение не видно',occlusion:'Контроль: мяч закрыли до сетки',short:'Контроль: след закончился далеко от сетки',lob:'Контроль: свеча',opposite:'Контроль: сигнал с противоположной стороны',serve:'Контроль: подача',noOutline:'Контроль: неполный контур мяча',noDepth:'Контроль: распознан только центр'};
 const why={missing_depth:'Есть отметки центра, но по ним нельзя подтвердить достижение плоскости сетки',contact:'Достижение сетки ниже ленты подтверждено одним ракурсом',opposite_veto:'Есть сигнал с противоположной половины; автоматическое решение заблокировано',unverified_reach:'Достижение сетки ниже ленты не подтверждено',unknown_phase:'Контакт возможен, но это не подтверждённый открытый розыгрыш',pending:'Не завершено окно проверки второй половины',conflict:'Противоречащие друг другу подтверждения'};
 for(const id of ['real',...d.controls.map(c=>c.id)]){
  const o=document.createElement('option');o.value=id;o.textContent=title[id];el('sw21Case').appendChild(o);
 }
 function show(){
  const id=el('sw21Case').value;
  const r=id==='real'?lowNet21(d.trials.find(t=>t.offset===d.offset).frames,makeSwoosh11(.12),{calibrated:true,phase:'rally'}):trialLow21(id).result;
  el('sw21Result').textContent=(r.decision?'Очко дальней паре · ':'Очко не начислено · ')+(why[r.status]??r.status)+'.';
  el('sw21Detail').textContent='Отметки мяча: '+r.stats.observations+' · с оценкой глубины: '+r.stats.depth+(r.decision?' · решение через '+Math.round(1000*(r.decision.readyAt-r.decision.t))+' мс при отсутствии видимого падения':'')+'.';
 }
 el('sw21Case').value='real';el('sw21Case').addEventListener('change',show);el('sw21Run').addEventListener('click',show);show();
})();
