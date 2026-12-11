(()=>{
 const $=s=>document.getElementById(s), d=JSON.parse($('sw11Data').textContent);
 const picker=$('sw11Point'), base=$('sw11Baseline'), slider=$('sw11Time'), ids=['Л1','Л2','П1','П2'];
 const fmt=t=>String(Math.floor(t/60)).padStart(2,'0')+':'+(t%60).toFixed(2).padStart(5,'0');
 const pair=s=>s===1?'дальней паре':'ближней паре';
 const label=x=>x?.decision?'+1 '+pair(x.decision.winnerSide):x?'Без решения':'Не оценивалось';
 const manual=id=>{const x=d.reference[String(id)];return x?.winner?pair(x.winner)+' · '+x.reason:(x?.reason||'Не сверено');};
 const mode=r=>r.modes[base.value]??r.modes['0.12'];
 const row=()=>d.rows.find(r=>r.id===Number(picker.value))??d.rows[1];
 function listing(){
  const m=d.rows.map(mode), tested=m.filter(x=>x.tested).length, scored=m.filter(x=>x.verdict?.decision).length;
  $('sw11Badge').textContent=tested+' из '+m.length+' проверены · '+scored+' начислено · '+(tested-scored)+' без решения';
  $('sw11Rows').replaceChildren();
  for(const r of d.rows){
   const el=document.createElement('tr'), x=mode(r);
   for(const s of ['№'+r.id+' · '+fmt(r.startframe/50),label(x.verdict),x.tested?x.stats.both+' из '+x.stats.sourceWithPositions:'—',manual(r.id)]){
    const c=document.createElement('td');c.textContent=s;el.appendChild(c);
   }
   $('sw11Rows').appendChild(el);
  }
 }
 function paint(){
  const x=mode(row()), f=x.frames[Number(slider.value)];
  $('sw11TimeLabel').textContent=f?fmt(f.t):'Нет данных для четырёх камер';
  for(let i=0;i<ids.length;i++){
   const c=$('sw11c'+i), g=c.getContext('2d'), o=f?.observations.find(y=>y.id===ids[i]);
   g.fillStyle='#142238';g.fillRect(0,0,c.width,c.height);
   g.strokeStyle='#334a62';g.strokeRect(8,8,c.width-16,c.height-16);
   g.fillStyle='#afc4db';g.font='13px system-ui';g.fillText(!f?'Не оценивалось':o?'Мяч наблюдается':'Нет наблюдения',16,27);
   if(o){g.fillStyle='#d8f859';g.beginPath();g.arc(o.u*c.width/1280,o.v*c.height/800,4,0,Math.PI*2);g.fill();}
  }
  const cv=$('sw11Court'),ctx=cv.getContext('2d'), q=f?d.positions[Math.round(f.t*50)]:null;
  const X=y=>17+y*23.3,Y=x=>17+x*21.6;
  ctx.fillStyle='#13514a';ctx.fillRect(0,0,500,250);
  ctx.strokeStyle='#e7eaef';ctx.strokeRect(X(0),Y(0),X(20)-X(0),Y(10)-Y(0));
  for(const x of [3.05,10,16.95]){
   ctx.beginPath();ctx.moveTo(X(x),Y(0)); ctx.lineTo(X(x),Y(10));ctx.stroke();
  }
  ctx.beginPath();ctx.moveTo(X(3.05),Y(5));ctx.lineTo(X(16.95),Y(5));ctx.stroke();
  if(q)for(let i=0;i<4;i++){ctx.fillStyle=i<2?'#ff8b67':'#75d9f7';ctx.beginPath();ctx.arc(X(q[2*i+1]),Y(q[2*i]),7,0,Math.PI*2);ctx.fill();}
  else {ctx.fillStyle='#fff';ctx.fillText('Нет координат игроков на этом кадре',24,240);}

 }
 function render(rerun=false){
  const r=row(), x=mode(r),s=x.stats;
  const cv=d.coverage.windows[r.id];
  const verdict=rerun&&x.tested?judgeSwoosh11(x.frames,makeSwoosh11(Number(base.value))):x.verdict;
  $('sw11Headline').textContent='Отрезок №'+r.id+' · '+label(verdict);
  $('sw11Detail').textContent=x.tested?
   [(verdict.decision?verdict.decision.reason+' · начислено в '+fmt(verdict.decision.readyAt):verdict.abstention),
    'Мяч в ≥1 камере: '+s.any+' кадров; в обеих камерах одной пары: '+s.both+' из '+s.sourceWithPositions+' кадров с координатами мяча и игроков.',
    'По камерам: '+Object.entries(s.counts).map(([k,v])=>k+' '+v).join(' · ')].join(' '):
   'Недостаточно размеченных позиций игроков. Исходных 3D-кандидатов мяча: '+s.source+'; проверка без тел игроков не используется для счёта.';
  $('sw11Detail').textContent+=' Позиции игроков: '+cv.author+' кадров из таблицы, '+cv.detected+' из видео, '+cv.interpolated+' интерполированы, '+cv.missing+' пропущено.';
  $('sw11Ref').textContent='Ручная сверка (не вход SWOOSH): '+manual(r.id);
  $('sw11Handoff').textContent=verdict?.handoffs?.length?'Переходы между парами: '+verdict.handoffs.map(v=>fmt(v.start)+' → '+fmt(v.end)+' ('+v.ms+' мс): '+v.label).join('; '):
   'Переход между парами на этом отрезке не зарегистрирован.';
  slider.max=String(Math.max(0,x.frames.length-1));slider.disabled=!x.frames.length;
  const at=verdict?.decision?.readyAt;
  slider.value=String(at?Math.max(0,x.frames.findIndex(f=>f.t+eps>=at)):Math.max(0,x.frames.findIndex(f=>f.observations.length)));
  paint();
 }
 for(const r of d.rows){const opt=document.createElement('option');opt.value=String(r.id);opt.textContent='№'+r.id+' · '+fmt(r.startframe/50)+'–'+fmt(r.endframe/50);picker.appendChild(opt);}
 picker.value='2';base.value='0.12';
 picker.addEventListener('change',()=>render());
 base.addEventListener('change',()=>{listing();render();});
 slider.addEventListener('input',paint);
 $('sw11Run').addEventListener('click',()=>render(true));
 listing();render();
})();
