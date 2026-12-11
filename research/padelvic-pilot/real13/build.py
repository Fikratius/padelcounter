from pathlib import Path
src=Path('SWOOSH-PadelVic-2plus2-player-tracks.html').read_text()
rows=Path('real13/audit.json').read_text()
panel='''<section id="sw13" class="panel">
 <div class="sectionHead"><h2>SWOOSH 2+2 · четыре спорные концовки</h2><span id="sw13Badge" class="pill"></span></div>
 <p>Оригиналы Panasonic и GoPro дают только исходные точки. После ручной проверки мяч выделен на отдельных кадрах и заново спроецирован в четыре виртуальные камеры. Разметка победителя не передавалась алгоритму.</p>
 <div class="tableWrap"><table aria-label="Повторный прогон"><thead><tr><th>Отрезок</th><th>Новые 3D-кадры (в окне аудита)</th><th>Видит хотя бы одна камера</th><th>Видят обе камеры пары</th><th>Счётчик</th></tr></thead><tbody id="sw13Rows"></tbody></table></div>
 <div class="controls"><label>Эпизод <select id="sw13Select"></select></label> <label>Сдвиг GoPro <select id="sw13Shift"></select></label></div>
 <p id="sw13Finding" class="note" role="status"></p><p id="sw13Sensitivity" class="note"></p>
 <p class="note">Видимость посчитана на исходной частоте стенда 25 кадр/с и только там, где есть координаты игроков. Точки вне официальной границы отрезка сохранены для диагностики, но не начисляют очко. Сдвиг камер подобран по совпадению лучей, а не по счёту; точная аппаратная синхронизация не установлена. Положение мяча около плоскости сетки чувствительно к этой погрешности.</p>
 <button id="sw13Export" type="button">Скачать протокол и 3D-точки</button>
 </section>'''
js=r'''
(()=>{
 const d=JSON.parse(document.getElementById('sw13Data').textContent), $=x=>document.getElementById(x);
 const desc={10:'После верхнего удара отдельно видны пролёт и отрезок у ближней пары. Значительная часть точек после границы исходного отрезка; решающий контакт отдельно не доказан.',12:'В исходнике виден движущийся мяч рядом с другим, неподвижным. После уточнения в модели одна камера иногда видит мяч, но пара не даёт устойчивого стереоподтверждения у сетки.',17:'Восстановлен короткий участок движения до потери мяча около дальней пары. Сам решающий момент не восстановлен; это ограничение исходника, а не доказанная слепая зона SWOOSH.',20:'Старый автоматический кандидат был у правого стекла. Подтверждённый по кадрам мяч идёт к сетке и опускается рядом. Лучи не позволяют надёжно определить сторону у сетки; в этом прогоне нет кадров, где его видят обе камеры одной пары.'};
 const v=x=>x.decision?'Начислено':'Без решения';
 for(const r of d){
   const z=r.trials[String(r.offset)], tr=document.createElement('tr');
   for(const s of ['№'+r.id+' · '+r.range.join('–')+' с',z.total+' ('+z.within+' в границах исходного отрезка)',z.any,z.both,v(z)]){const td=document.createElement('td');td.textContent=s;tr.appendChild(td);}
   $('sw13Rows').appendChild(tr);
   const o=document.createElement('option');o.value=r.id;o.textContent='№'+r.id+' · '+r.range.join('–')+' с';$('sw13Select').appendChild(o);
 }
 $('sw13Badge').textContent=d.filter(r=>r.trials[String(r.offset)].decision).length+' из '+d.length+' начислено';
 const current=()=>d.find(r=>String(r.id)===String($('sw13Select').value))??d[0];
 function render(init){
  const r=current(),p=$('sw13Shift');
  if(init){p.replaceChildren();for(const t of Object.keys(r.trials).sort((a,b)=>a-b)){const o=document.createElement('option');o.value=t;o.textContent=(Number(t)*1000)+' мс'+(String(r.offset)===t?' · рабочий вариант':'');p.appendChild(o);}p.value=String(r.offset);}
  const x=r.trials[p.value]??r.trials[String(r.offset)];
  $('sw13Finding').textContent=desc[r.id];
  $('sw13Sensitivity').textContent='Для выбранного сдвига: '+x.total+' 3D-точек в разобранной концовке, '+x.both+' кадров с двумя ракурсами SWOOSH в исходном отрезке. '+v(x)+'.';
 }
 $('sw13Select').value='12';$('sw13Select').addEventListener('change',()=>render(true));$('sw13Shift').addEventListener('change',()=>render(false));
 $('sw13Export').addEventListener('click',()=>{const a=document.createElement('a'),u=URL.createObjectURL(new Blob([JSON.stringify(d,null,2)],{type:'application/json'}));a.href=u;a.download='SWOOSH-PadelVic-four-endings.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),400);});
 render(true);
})();
'''
src=src.replace('<main>','<main>'+panel+'<details class="panel"><summary>Предыдущий прогон 54 отрезков (до уточнения мяча)</summary>',1)
src=src.replace('</main><script>','</details></main><script>',1)
src=src.replace('</body></html>','<script type="application/json" id="sw13Data">'+rows+'</script><script>'+js+'</script></body></html>',1)
Path('SWOOSH-PadelVic-four-endings.html').write_text(src)
