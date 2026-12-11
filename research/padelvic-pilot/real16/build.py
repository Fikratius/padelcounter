from pathlib import Path
src=Path('SWOOSH-PadelVic-labelled-endings.html').read_text();p=Path('real16')
panel='''<section id="sw16" class="panel">
 <div class="sectionHead"><h2>SWOOSH · независимая проверка счёта</h2><span class="pill">Сборка 2+2 без изменения оптики</span></div>
 <p><b>Сквозной матч против официального протокола не подтверждён.</b> Для PadelVic есть ручная сверка по двум исходным видео, а не официальный журнал очков. Данные разных матчей не смешиваются.</p>
 <p id="sw16Published" class="note"></p>
 <div class="tableWrap"><table aria-label="Причины решений SWOOSH"><thead><tr><th>Отрезок</th><th>Ручная сверка</th><th>Решение SWOOSH</th><th>Причина / наблюдения</th></tr></thead><tbody id="sw16Rows"></tbody></table></div>
 <details open><summary>Честное сравнение с поочковым журналом того же матча</summary>
  <div class="controls">
   <label>JSON с независимым счётом <input id="sw16Ref" type="file" accept=".json,application/json"></label>
   <label>JSON с журналом SWOOSH <input id="sw16Opt" type="file" accept=".json,application/json"></label>
   <button id="sw16Compare" type="button">Сверить очко за очком</button>
  </div>
  <p id="sw16Output" role="status">Нужны два независимых журнала одного матча с общей временной шкалой.</p>
  <div class="tableWrap"><table aria-label="Расхождения в счёте"><thead><tr><th>Время</th><th>Официальная команда</th><th>Команда SWOOSH</th><th>Результат</th></tr></thead><tbody id="sw16Diff"></tbody></table></div>
  <p class="note">Схема: оба файла указывают одинаковые matchId и clockId. Эталон: complete:true и points:[{t,team}]. SWOOSH: events:[{t,team}]. Время t в секундах, team: 0 или 1. Журнал судьи читается только после сохранения решений счётчика; он не изменяет счёт.</p>
 </details>
 <p class="note">Введена защита журнала: один розыгрыш начисляется один раз; абстенция, конфликт сигналов или неизвестная привязка половин к командам не обновляют подтверждённый счёт. Это не восстанавливает невидимый контакт.</p>
 <button id="sw16Export" type="button">Скачать протокол диагностики</button>
 </section>'''
js=r'''
(()=>{
 const $=s=>document.getElementById(s), d=JSON.parse($('sw16Data').textContent), p=d.published;
 const names={coverage:'Не хватает общего обзора у решающего контакта',depth_contact:'Высота около пола нестабильна; правило отскока не получило надёжного входа',terminal_tracking:'Теряется решающая часть исходной траектории',coverage_then_rule:'Обе камеры видели подход, но не момент контакта',control_awarded:'Положительный контроль',control_no_point:'Пауза, начисление не нужно',unresolved:'Недостаточно данных для диагноза'};
 const ref=r=>r.quality==='no_point'?'Очко не играется':r.winner===1?'Дальняя пара':r.winner===-1?'Ближняя пара':'Не подтверждено';
 const namesCompare={correct:'Совпало',wrong:'Не та команда',missed:'Пропуск',extra:'Лишнее',ambiguous:'Неоднозначно'};
 const cells=(parent,vals)=>{const a=document.createElement('tr');for(const z of vals){const td=document.createElement('td');td.textContent=String(z);a.appendChild(td);}parent.appendChild(a);};
 for(const r of d.padelvic.cases){
  const pair=r.evidence.decisivePairRange;
  const why=names[r.failure]+(pair?' · общие кадры в решающий интервал: '+pair.join('–'):'');
  cells($('sw16Rows'),['№'+r.id,ref(r.reference),r.renderedOutcome?s(r.renderedOutcome.winnerSide):'Без решения',why]);
 }
 function s(x){return x===1?'Дальняя пара':'Ближняя пара';}
 const q=document.createElement('a');q.href=p.sources.results;q.textContent='официальный результат';q.rel='noopener';q.target='_blank';
 const z=document.createElement('a');z.href=p.sources.point_by_point;z.textContent='публичный поочковый журнал';z.rel='noopener';z.target='_blank';
 const x=$('sw16Published');x.textContent='Малага P1: проверено '+p.pointsChecked+' опубликованных переходов счёта в отдельных геймах при заданных победителях; '+p.completeGames+' геймов без обнаруженных пропусков. Один гейм в журнале неполный. Это тест арифметики, а не видео. Источники: ';
 x.appendChild(q);const mid=document.createElement('span');mid.textContent=' · ';x.appendChild(mid);x.appendChild(z);
 function present(r){const tb=$('sw16Diff');tb.replaceChildren();
  $('sw16Output').textContent=Object.entries(r.counts).map(([k,n])=>namesCompare[k]+': '+n).join(' · ');
  for(const z of r.rows)cells(tb,[z.official.t,z.official.team,z.optical?.team??'—',namesCompare[z.status]]);
  for(const z of r.extras)cells(tb,[z.t,'—',z.team,namesCompare.extra]);
 }
 $('sw16Compare').addEventListener('click',async()=>{
   try{
    const a=$('sw16Ref').files?.[0],b=$('sw16Opt').files?.[0];if(!a||!b)throw Error('Нужны оба журнала');
    const [r,o]=await Promise.all([a.text(),b.text()]);present(compareOfficial16(JSON.parse(o),JSON.parse(r)));
   }catch(e){$('sw16Diff').replaceChildren();$('sw16Output').textContent='Сверка не выполнена: '+String(e.message);}
 });
 $('sw16Export').addEventListener('click',()=>{const a=document.createElement('a'),u=URL.createObjectURL(new Blob([JSON.stringify(d,null,2)],{type:'application/json'}));a.href=u;a.download='SWOOSH-independent-score-audit.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),400);});
})();
'''
src=src.replace('<main>','<main>'+panel+'<details class="panel"><summary>Предыдущие прогоны, видео и разметка концовок</summary>',1)
src=src.replace('</main><script>','</details></main><script>',1)
src=src.replace('</body></html>','<script type="application/json" id="sw16Data">'+(p/'results.json').read_text()+'</script><script>'+(p/'ledger.js').read_text()+js+'</script></body></html>',1)
Path('SWOOSH-independent-score-audit.html').write_text(src)
