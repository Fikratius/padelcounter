from pathlib import Path
src=Path('SWOOSH-PadelVic-four-endings.html').read_text()
panel='''<section id="sw14" class="panel">
 <div class="sectionHead"><h2>SWOOSH 2+2 · новая выборка Panasonic</h2><span id="sw14Badge" class="pill"></span></div>
 <p>Продолжение одной реальной любительской записи после 17:32, не новые матчи. Panasonic и GoPro служат источником для восстановления, очки проверяются по виртуальным ракурсам корпуса под лентой.</p>
 <p class="note" id="sw14Fit"></p>
 <div class="controls"><label>Эпизод <select id="sw14Pick"></select></label> <label>Модель <select id="sw14Yaw"></select></label></div>
 <p id="sw14Info" role="status"></p><p id="sw14Ref" class="note"></p>
 <label>Кадр записи <input id="sw14Time" type="range" min="0" max="0" value="0"> <span id="sw14Stamp"></span></label>
 <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px">
  <div><b>Ближняя 1 · Л1</b><canvas id="sw14Cam0" width="320" height="200"></canvas></div><div><b>Ближняя 2 · Л2</b><canvas id="sw14Cam1" width="320" height="200"></canvas></div>
  <div><b>Дальняя 1 · П1</b><canvas id="sw14Cam2" width="320" height="200"></canvas></div><div><b>Дальняя 2 · П2</b><canvas id="sw14Cam3" width="320" height="200"></canvas></div>
 </div>
 <p class="note">Координаты отмечают кандидатов мяча, а не видео. Неоднозначные траектории не идут в зачёт. Паузы оставлены как отрицательный контроль. Один и тот же порядок действий применён к двум углам; проверочные отрезки не использовались для выбора угла.</p>
 <details><summary>Протокол по всем новым отрезкам</summary><div class="tableWrap"><table aria-label="Новые отрезки"><thead><tr><th>Отрезок</th><th>Выборка</th><th>Чистых 3D-кандидатов / исходных</th><th>Два ракурса · базовый / пробный</th><th>Ручная сверка</th></tr></thead><tbody id="sw14Table"></tbody></table></div></details>
 <button id="sw14Export" type="button">Скачать протокол новых эпизодов</button>
 </section>'''
js=r'''
(()=>{
 const $=s=>document.getElementById(s), d=JSON.parse($('sw14Data').textContent),pick=$('sw14Pick'),yaw=$('sw14Yaw'),range=$('sw14Time'),ids=['Л1','Л2','П1','П2'];
 const b=d.layout.base,y=d.layout.picked;
 const clock=t=>String(Math.floor(t/60)).padStart(2,'0')+':'+(t%60).toFixed(2).padStart(5,'0');
 const group=r=>r.split==='holdout'?'Отложенная проверка':'Разбор';
 const ref=r=>r.ref.note??'Победитель не размечен';
 const all=d.rows.length, hold=d.rows.filter(r=>r.split==='holdout').length;
 $('sw14Badge').textContent=all+' новых отрезков · '+hold+' отложено';
 $('sw14Fit').textContent='Калибровка только на предыдущих данных: разворот ±'+b.yaw+'° → ±'+y.yaw+'° даёт '+b.both+' → '+y.both+' кадров с мячом в обеих камерах пары. В старых проблемных эпизодах у сетки одна или больше камер видели мяч на '+b.net.any+' → '+y.net.any+' восстановленных точках. Пробный режим не заменяет базовый.';
 for(const val of [b.yaw,y.yaw]){
   const o=document.createElement('option');o.value=String(val);o.textContent='±'+val+'° · '+(val===b.yaw?'базовый':'пробный');yaw.appendChild(o);
 }
 for(const r of d.rows){
   const o=document.createElement('option');o.value=String(r.id);o.textContent='№'+r.id+' · '+clock(r.start)+'–'+clock(r.end);pick.appendChild(o);
   const tr=document.createElement('tr');
   for(const v of [o.textContent,group(r),r.filtered+' / '+r.original,r.compare[b.yaw].stats.both+' / '+r.compare[y.yaw].stats.both,ref(r)]){const n=document.createElement('td');n.textContent=v;tr.appendChild(n);}
   $('sw14Table').appendChild(tr);
 }
 const row=()=>d.rows.find(r=>String(r.id)===String(pick.value))??d.rows[0];
 function paint(){
  const o=row()?.compare[yaw.value||b.yaw],f=o?.packed[Number(range.value)];$('sw14Stamp').textContent=f?clock(f.t):'Нет данных';
  for(let i=0;i<ids.length;i++){
   const cv=$('sw14Cam'+i),g=cv.getContext('2d'),v=f?.observations.find(q=>q.id===ids[i]);
   g.fillStyle='#142238';g.fillRect(0,0,320,200);
   g.fillStyle='#afc4db';g.fillText(v?'Кандидат мяча':'Нет наблюдения',13,18);
   if(v){g.fillStyle='#d8f859';g.beginPath();g.arc(v.u/4,v.v/4,4,0,Math.PI*2);g.fill();}
  }
 }
 function update(){
  const r=row();if(!r)return;
  const x=r.compare[yaw.value||b.yaw];range.max=String(Math.max(0,x.packed.length-1));range.value=String(Math.max(0,x.packed.findIndex(o=>o.observations.length)));
  $('sw14Info').textContent=group(r)+'. Как минимум одна камера: '+x.stats.any+'; обе камеры пары: '+x.stats.both+'. '+(x.filtered.decision?'Сигнал алгоритма о начислении, не подтверждён как очко':'Не начислено')+'.';
  $('sw14Ref').textContent='Ручная сверка: '+ref(r);
  paint();
 }
 pick.value=String(d.rows.find(r=>r.ref.state==='active_unresolved')?.id??d.rows[0]?.id);yaw.value=String(b.yaw);
 pick.addEventListener('change',update);yaw.addEventListener('change',update);range.addEventListener('input',paint);
 $('sw14Export').addEventListener('click',()=>{const a=document.createElement('a'),u=URL.createObjectURL(new Blob([JSON.stringify(d,null,2)],{type:'application/json'}));a.href=u;a.download='SWOOSH-PadelVic-expanded-benchmark.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),400);});
 update();
})();
'''
src=src.replace('<main>','<main>'+panel+'<details class="panel"><summary>Предыдущие прогоны и четыре спорные концовки</summary>',1)
src=src.replace('</main><script>','</details></main><script>',1)
src=src.replace('</body></html>', '<script type="application/json" id="sw14Data">'+Path('real14/eval.json').read_text()+'</script><script>'+js+'</script></body></html>',1)
Path('SWOOSH-PadelVic-expanded-benchmark.html').write_text(src)
