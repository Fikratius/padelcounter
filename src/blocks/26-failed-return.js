/* A classifier can leave the cause blank. A terminal event still needs
   positive evidence and a known active, same-ball, same-side return. */
function resolveEnd22({rally,ends=[],returns=[],readyAt}){
 const no=(status)=>({decision:null,status});
 if(!rally||rally.phase!=='rally'||rally.confirmed!==true||![-1,1].includes(rally.receivingSide)||
    !Number.isFinite(rally.since)||!Number.isFinite(readyAt)||rally.since>=readyAt||
    typeof rally.ballId!=='string'||!rally.ballId) return no('unknown_phase');
 const observed=ends.filter(e=>e.confirmed===true&&e.ballId===rally.ballId&&
   ['dead-rest','second-floor','low-net'].includes(e.kind)&&Number.isFinite(e.t)&&Number.isFinite(e.readyAt)&&e.t<=e.readyAt&&
   e.t>=rally.since&&e.readyAt<=readyAt);
 if(!observed.length)return no('no_terminal');
 if(observed.some(e=>e.side!==rally.receivingSide))return no('conflicting_sides');
 const first=observed.sort((a,b)=>a.readyAt-b.readyAt)[0];
 if(returns.some(e=>e.ballId===rally.ballId&&e.confirmed===true&&e.t>=rally.since&&e.t<=readyAt))return no('returned');
 return {status:'awarded',decision:{kind:'failed-return',winnerSide:-rally.receivingSide,t:first.t,readyAt:first.readyAt,proof:first.kind}};
}
function rest22(rows){
 const out=[];
 if(!Array.isArray(rows)||rows.length<12)return out;
 const dist=(a,b)=>Math.hypot(a.p.x-b.p.x,a.p.y-b.p.y,a.p.z-b.p.z);
 for(let i=8;i<rows.length;i++){
  const a=rows[i],side=Math.sign(a.p.x);
  if(!side)continue;
  const near=rows.slice(Math.max(0,i-60),i+1).filter(b=>a.t-b.t<=.39);
  if(near.length<7||a.t-near[0].t<.29)continue;
  const floor=a.p.z>=R-.02&&a.p.z<=R+.024;
  if(!floor||near.some((b,j)=>b.p.z<R-.02||b.p.z>R+.024||Math.sign(b.p.x)!==side||dist(a,b)>.065||(j>0&&b.t-near[j-1].t>.064)))continue;
  const k=rows.indexOf(near[0]);
  const lead=rows.slice(Math.max(0,k-22),k+1).filter(b=>near[0].t-b.t<=.49);
  if(lead.length<5||lead.some((b,j)=>Math.sign(b.p.x)!==side||b.p.z<R-.026||
      (j>0&&(b.t-lead[j-1].t>.067||dist(b,lead[j-1])>17*(b.t-lead[j-1].t)+.045))))continue;
  if(!lead.some(b=>b.p.z>=R+.16)||dist(lead[0],near[0])<.17)continue;
  // A motion sequence linked by consecutive stereo samples comes to rest.
  // Return only the first such terminal; no extrapolated disappearance.
  out.push({kind:'dead-rest',side,t:near[0].t,readyAt:a.t,before:lead.length,after:near.length});
  break;
 }
 return out;
}
function judgeReturn22(frames,cameras,rally){
 const rows=stereo11(frames,cameras), base=judgeSwoosh11(frames,cameras), end=rest22(rows);
 const readyAt=frames.at(-1)?.t??-Infinity;
 // Require exact upstream identified return and refuse to transfer it to a new ball.
 const returns=rally?.returns??[];
 const shot=resolveEnd22({
  rally,returns,readyAt,
  ends:end.map(e=>({...e,confirmed:true,ballId:rally?.ballId}))
 });
 return {base,receiving:rally?.receivingSide??null,stereo:rows.length,end,status:shot.status,decision:shot.decision};
}
function exampleReturn22(kind){
 const cams=makeSwoosh11(.12), frames=[];
 const ground=.34, paused=.60, x0=-2.7;
 for(let i=0;i<=120;i++){
  const t=i/100;let x,z;
  if(t<ground){x=x0+2.25*t;z=R+1.5*(ground-t)+.3*(ground-t)**2;}
  else if(kind==='first'||kind==='legal'){
   const u=t-ground;x=x0+2.25*ground+1.10*u;
   z=kind==='first'?(u<=.31?R+1.5*u-4.9*u*u:R+1.5*.31-4.9*.31*.31+1.4*(u-.31)):
    R+1.25*u+(u>.17?2.45*(u-.17):0);
   z=Math.max(R,z);
  }else if(kind==='otherBall'){
   // An unrelated stationary ball becomes visible at a different location.
   x=-1.05;z=R;
  }else{
   const u=Math.min((t-ground)/(paused-ground),1);
   x=x0+2.25*ground+.18*(2*u-u*u);z=R;
  }
  const p=V(x,.41,z), observations=[];
  if(!(kind==='missing'&&t>=.39)&&!(kind==='gap'&&t>.29&&t<.47)){
   for(const c of cams.filter(c=>c.s===-1)){
    const o=observe(c,p,[]);
    if(o.ok)observations.push({id:c.id,u:o.q.u*W,v:o.q.v*H});
   }
  }
  frames.push({t,observations});
 }
 const phase=kind==='serve'?'serve':'rally', side=kind==='wrongSide'?1:-1;
 const rally={phase,since:0,receivingSide:side,confirmed:kind!=='uncertain',ballId:'control',returns:kind==='correlatedReturn'?[{ballId:'control',confirmed:true,t:.46}]:[]};
 return judgeReturn22(frames,cams,rally);
}

(()=>{
 const el=id=>document.getElementById(id),d=JSON.parse(el('sw22Data').textContent);
 const title={real:'№12 · 03:16 · реконструкция',dead:'Мяч остановился на своей стороне, касание сетки неизвестно',first:'Первый отскок, игрок ещё может вернуть',legal:'Первый отскок и продолжение игры',otherBall:'Другой неподвижный мяч',missing:'Мяч пропал из кадра',gap:'Потеря наблюдений перед остановкой',serve:'Та же концовка на подаче',wrongSide:'Конфликт сторон',uncertain:'Фаза розыгрыша неизвестна',correlatedReturn:'Подтверждённый возврат того же мяча'};
 const why={no_terminal:'Конец розыгрыша не подтверждён',awarded:'Неудачный возврат подтверждён; касание сетки не требуется',conflicting_sides:'Сторона завершения не совпадает с принимающей',unknown_phase:'Не подтверждён открытый розыгрыш',returned:'Есть подтверждённый возврат того же мяча'};
 for(const id of ['real',...d.controls.map(c=>c.id)]){const o=document.createElement('option');o.value=id;o.textContent=title[id];el('sw22Case').appendChild(o);}
 function show(){
  const id=el('sw22Case').value;
  const r=id==='real'?judgeReturn22(d.focus,makeSwoosh11(.12),{phase:'rally',since:195.5,receivingSide:-1,confirmed:true,ballId:'screening-only'}):exampleReturn22(id);
  el('sw22Result').textContent=(r.decision?'Очко дальней паре · ':'Очко не начислено · ')+(why[r.status]??r.status)+'.';
  el('sw22Detail').textContent='Кадры с положением мяча из двух камер: '+r.stereo+' · подтверждённых остановок в кадре: '+r.end.length+' · прежняя логика: '+(r.base.decision?'начисляла очко':'без очка')+'.';
 }
 el('sw22Case').value='real';el('sw22Case').addEventListener('change',show);el('sw22Run').addEventListener('click',show);show();
})();
