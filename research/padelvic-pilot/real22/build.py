from pathlib import Path
src=Path('SWOOSH-net-without-drop.html').read_text()
p=Path('real22')
panel='''<section id="sw22" class="panel">
 <div class="sectionHead"><h2>SWOOSH · очко за неудачный возврат</h2><span class="pill">Без обязательного диагноза «сетка»</span></div>
 <p><b>Засчитываем, когда видно, что тот же мяч закончил розыгрыш на стороне принимающей пары.</b> Например, мяч был в движении, опустился и остановился на полу, хотя сам удар о сетку не виден. Первый отскок, пауза в наблюдениях или исчезновение мяча не заканчивают розыгрыш.</p>
 <p><label>Сцена <select id="sw22Case"></select></label> <button type="button" id="sw22Run">Прогнать</button></p><p id="sw22Result" role="status"></p><p id="sw22Detail" class="note"></p>
 <p class="note">На №12 независимое видео указывает на очко дальней паре, но сохранённые наблюдения виртуального корпуса не подтверждают остановку мяча. Ручная оценка не подаётся в алгоритм. Приёмная сторона задана только для изолированной диагностики, чтобы проверить именно наличие конца розыгрыша.</p>
</section>'''
js=r'''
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
'''
src=src.replace('<main>','<main>'+panel,1)
src=src.replace('</body></html>',f'<script type="application/json" id="sw22Data">{(p/"result.json").read_text()}</script><script>{(p/"end.js").read_text()}{js}</script></body></html>',1)
Path('SWOOSH-failed-return.html').write_text(src)
