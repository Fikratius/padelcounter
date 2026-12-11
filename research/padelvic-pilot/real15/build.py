from pathlib import Path
src=Path('SWOOSH-PadelVic-expanded-benchmark.html').read_text()
p=Path('real15')
panel='''<section id="sw15" class="panel">
 <div class="sectionHead"><h2>SWOOSH 2+2 · ручная разметка концовок</h2><span class="pill" id="sw15Badge"></span></div>
 <p>Победителя и контакт определял отдельно по Panasonic и GoPro. В виртуальный счётчик эти метки не передаются. Корпус по центру ниже ленты, четыре камеры, базовый разворот ±25°.</p>
 <div class="tableWrap"><table aria-label="Сверка концовок"><thead><tr><th>Отрезок</th><th>Ручная сверка</th><th>Контакт</th><th>SWOOSH</th><th>Кадры в двух камерах пары</th></tr></thead><tbody id="sw15Rows"></tbody></table></div>
 <div class="controls"><label>Эпизод <select id="sw15Pick"></select></label><label>Сдвиг GoPro <select id="sw15Offset"></select></label></div>
 <p id="sw15Text" role="status"></p><p id="sw15Detail" class="note"></p>
 <label>Кадр концовки <input id="sw15Time" type="range" min="0" max="0" value="0"> <span id="sw15Stamp"></span></label>
 <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px">
  <div><b>Ближняя 1 · Л1</b><canvas id="sw15Cam0" width="320" height="200"></canvas></div><div><b>Ближняя 2 · Л2</b><canvas id="sw15Cam1" width="320" height="200"></canvas></div>
  <div><b>Дальняя 1 · П1</b><canvas id="sw15Cam2" width="320" height="200"></canvas></div><div><b>Дальняя 2 · П2</b><canvas id="sw15Cam3" width="320" height="200"></canvas></div>
 </div>
 <p class="note">Здесь показываются восстановленные координаты, а не видео. 50 кадр/с относится к покадровому просмотру концовки; основной сквозной прогон сделан в 25 кадр/с, чтобы сравнить одинаковые условия. При сдвиге источников меняются и 3D-координаты; не следует подбирать сдвиг по результату счёта.</p>
 <button id="sw15Export" type="button">Скачать разметку и протокол</button>
 </section>'''
js=r'''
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
'''
src=src.replace('<main>','<main>'+panel+'<details class="panel"><summary>Предыдущие тесты · длительная запись Panasonic</summary>',1)
src=src.replace('</main><script>','</details></main><script>',1)
src=src.replace('</body></html>','<script type="application/json" id="sw15Data">'+(p/'audit.json').read_text()+'</script><script>'+js+'</script></body></html>',1)
Path('SWOOSH-PadelVic-labelled-endings.html').write_text(src)
