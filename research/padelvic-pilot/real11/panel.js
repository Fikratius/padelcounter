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
 }
 function render(rerun=false){
  const r=row(), x=mode(r),s=x.stats;
  const verdict=rerun&&x.tested?judgeSwoosh11(x.frames,makeSwoosh11(Number(base.value))):x.verdict;
  $('sw11Headline').textContent='Отрезок №'+r.id+' · '+label(verdict);
  $('sw11Detail').textContent=x.tested?
   [(verdict.decision?verdict.decision.reason+' · начислено в '+fmt(verdict.decision.readyAt):verdict.abstention),
    'Мяч в ≥1 камере: '+s.any+' кадров; в обеих камерах одной пары: '+s.both+' из '+s.sourceWithPositions+' кадров с координатами мяча и игроков.',
    'По камерам: '+Object.entries(s.counts).map(([k,v])=>k+' '+v).join(' · ')].join(' '):
   'Недостаточно размеченных позиций игроков. Исходных 3D-кандидатов мяча: '+s.source+'; проверка без тел игроков не используется для счёта.';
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
