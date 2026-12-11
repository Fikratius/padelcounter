from pathlib import Path
src=Path('SWOOSH-independent-score-audit.html').read_text()
p=Path('real17')
panel='''<section class="panel" id="sw17">
<div class="sectionHead"><h2>SWOOSH · один розыгрыш, две пары камер</h2><span class="pill">Аудит передачи мяча</span></div>
<p id="sw17Total" role="status"></p>
<p>Смена половины в данных не считается доказательством перелёта. Неподтверждённая связь не закрывает розыгрыш и не добавляет мнимых касаний. Это разбор существующих записей виртуальных камер, а не новая проверка железа.</p>
<details open><summary>Посмотреть, где потерялся мяч</summary>
<label>Отрезок PadelVic <select id="sw17Case"></select></label>
<p id="sw17Decision"></p>
<div class="tableWrap"><table><thead><tr><th>Направление</th><th>Временной интервал, с</th><th>Разрыв</th><th>Причина</th></tr></thead><tbody id="sw17Rows"></tbody></table></div>
</details>
<p class="note">Порядок проверки: (1) отметить фактические перелёты по боковому видео и сравнить подхват; (2) отдельно проверить решающие контакты на той же записи; (3) провести слепой прогон и сверить очки с независимым журналом. Для зачёта нужен один и тот же матч, одна шкала времени и ноль пропущенных, неверных, лишних или неоднозначно сопоставленных очков.</p>
</section>'''
js=r'''
(()=>{
 const el=id=>document.getElementById(id), d=JSON.parse(el('sw17Data').textContent);
 const why={gap_limit:'Разрыв больше 480 мс, текущая модель не связывает',missing_flanks:'Мало близких наблюдений до или после',direction:'Направление не совпало',crossing:'Не подтверждён проход над сеткой',trajectory:'Траектории не сошлись',ballistic:'Совместимо со свободным полётом'};
 const side=x=>x===1?'дальняя':'ближняя', n=Object.values(d.counts).reduce((a,b)=>a+b,0);
 el('sw17Total').textContent=d.tested+' из '+d.windows+' отрезков прогнаны · '+n+' смен половины в восстановленных данных · '+(d.counts.ballistic??0)+' согласуются с перелётом по текущей проверке';
 for(const r of [...d.rows.filter(x=>x.handoffs.length),...d.rows.filter(x=>!x.handoffs.length)]){
   const opt=document.createElement('option');opt.value=String(r.id);opt.textContent='№'+r.id+' · '+r.handoffs.length+' разрывов/переходов';el('sw17Case').appendChild(opt);
   if(!el('sw17Case').value)el('sw17Case').value=opt.value;
 }
 function show(){
  const r=d.rows.find(x=>x.id===Number(el('sw17Case').value));if(!r)return;
  el('sw17Decision').textContent='Кадров с восстановленной позицией по двум камерам: '+r.vision+' · '+(r.award===null?'Очко не начислено: '+r.abstention:'Очко: '+side(r.award)+' пара')+(r.handoffs.length?'':' · Смена половины не обнаружена в данных.');
  const tb=el('sw17Rows');tb.replaceChildren();
  for(const h of r.handoffs){const tr=document.createElement('tr');for(const v of [side(h.from)+' → '+side(h.to),h.start.toFixed(2)+' → '+h.end.toFixed(2),h.ms+' мс',why[h.reason]]){const td=document.createElement('td');td.textContent=v;tr.appendChild(td);}tb.appendChild(tr);}
 }
 el('sw17Case').addEventListener('change',show);show();
})();
'''
src=src.replace('<main>','<main>'+panel,1)
src=src.replace('present(compareOfficial16(JSON.parse(o),JSON.parse(r)))','present(compareScore17(JSON.parse(o),JSON.parse(r)))',1)
src=src.replace("namesCompare[k]+': '+n).join(' · ');","namesCompare[k]+': '+n).join(' · ')+(r.firstDifference?' · Первое расхождение: '+r.firstDifference.t.toFixed(2)+' с ('+namesCompare[r.firstDifference.status]+') · До него совпало: '+r.verifiedPrefix:' · Все очки совпали');",1)
src=src.replace('</body></html>',f'<script type="application/json" id="sw17Data">{(p/"data.json").read_text()}</script><script>{(p/"trace.js").read_text()}{js}</script></body></html>',1)
Path('SWOOSH-audit-handoff-and-score.html').write_text(src)
