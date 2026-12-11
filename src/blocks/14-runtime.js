
(()=>{
 const $=s=>document.getElementById(s), d=JSON.parse($('sw15Data').textContent),pick=$('sw15Pick'),off=$('sw15Offset'),range=$('sw15Time');
 const s=x=>x===1?'дальняя пара':x===-1?'ближняя пара':'не определено';
 const answer=x=>x?.decision?s(x.decision.winnerSide):'без решения';
 const clock=t=>String(Math.floor(t/60)).padStart(2,'0')+':'+(t%60).toFixed(2).padStart(5,'0');
 const tags={net:'Сетка',floor_twice_likely:'Два отскока (вероятно)'};
 const v=d.votes, fresh=v.filter(r=>r.split==='fresh');
 $('sw15Badge').textContent=fresh.length+' новые концовки с победителем · '+fresh.filter(r=>r.answer?.decision).length+' начислено';
 const winner=r=>r.label.quality==='no_point'?'Очко не играется':s(r.label.winner);
 function choose(){return v.find(r=>String(r.label.id)===String(pick.value))??v[0];}
 function branch(r){return r.variants?.[off.value]??r.variants?.[String(r.referenceOffset)];}
 for(const r of v){
  const td=(tr,t)=>{const a=document.createElement('td');a.textContent=t;tr.appendChild(a);};
  const mark='№'+r.label.id+' · '+clock(r.label.t[0])+'–'+clock(r.label.t[1]);
  const tr=document.createElement('tr');
  for(const z of [mark,winner(r),tags[r.label.contact]??'Не подтверждён',r.premature?'Ошибка: преждевременно':answer(r.answer),r.split==='fresh'?r.exposure.both:'—'])td(tr,z);
  $('sw15Rows').appendChild(tr);
  const a=document.createElement('option');a.value=String(r.label.id);a.textContent=mark;pick.appendChild(a);
 }
 function paint(){
  const o=branch(choose()), f=o?.terminal.frames[Number(range.value)];$('sw15Stamp').textContent=f?clock(f.t):'Нет покадровой разметки в этом представлении';
  for(let i=0;i<4;i++){
   const cv=$('sw15Cam'+i),g=cv.getContext('2d'),v=f?.observations.find(q=>q.id===['Л1','Л2','П1','П2'][i]);
   g.fillStyle='#142238';g.fillRect(0,0,320,200);
   g.fillStyle='#afc4db';g.fillText(v?'Мяч наблюдается':'Нет наблюдения',13,18);
   if(v){g.fillStyle='#d8f859';g.beginPath();g.arc(v.u/4,v.v/4,4,0,Math.PI*2);g.fill();}
  }
 }
 function update(init){
  const r=choose();if(init){off.replaceChildren();if(r.variants)for(const k of Object.keys(r.variants).sort((a,b)=>a-b)){
   const a=document.createElement('option');a.value=k;a.textContent=(Number(k)*1000)+' мс'+(String(r.referenceOffset)===k?' · рабочий':'');off.appendChild(a);
  }off.value=String(r.referenceOffset??'');off.disabled=!r.variants;}
  const z=branch(r), f=z?.terminal;
  range.max=String(Math.max(0,(f?.frames.length??0)-1));range.value=String(Math.max(0,f?.frames.findIndex(x=>x.observations.length)??0));
  $('sw15Text').textContent='Ручная сверка: '+r.label.note;
  $('sw15Detail').textContent=z?('В сквозном тесте: до старой границы '+answer(z.trim.verdict)+', с добавленными 0,6 с '+answer(z.full.verdict)+'. В концовке 50 кадр/с: '+f.stats.source+' восстановленных точек, '+f.stats.both+' в обеих камерах пары. '+(z.full.verdict.abstention??'')):('Результат SWOOSH: '+answer(r.answer)+'.');
  paint();
 }
 pick.value='36';pick.addEventListener('change',()=>update(true));off.addEventListener('change',()=>update(false));range.addEventListener('input',paint);
 $('sw15Export').addEventListener('click',()=>{const a=document.createElement('a'),u=URL.createObjectURL(new Blob([JSON.stringify(d,null,2)],{type:'application/json'}));a.href=u;a.download='SWOOSH-PadelVic-labelled-endings.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),400);});
 update(true);
})();
