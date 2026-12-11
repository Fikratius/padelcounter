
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
