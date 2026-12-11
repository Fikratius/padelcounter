(()=>{
 const $=s=>document.getElementById(s);
 const fixtures=v9Fixtures(), picker=$('v9Case');
 for(const x of fixtures){const o=document.createElement('option');o.value=x.id;o.textContent=x.name;picker.appendChild(o);}
 const clean={review:'нужна проверка',repeat:'повтор той же попытки',live:'корректная подача', 'second-serve':'первая ошибка → вторая подача','double-fault':'двойная ошибка'};
 function run(){
   const x=fixtures.find(a=>a.id===picker.value)||fixtures[0];
   $('v9Gold').textContent='Эталон: '+x.expected;
   const body=$('v9Rows');body.textContent='';
   for(const [m,label] of [['face','Линзы на сторонах корпуса'],['mesh','Взгляд через сетку']]){
    const r=runSyntheticRef(x.scene,()=>[],m,120,x.rally?{phase:'rally'}:{});
    const useful=r.serveLog.filter(e=>e.state!=='review').at(-1);
    const verdict=r.decision?'Очко '+(r.decision.winnerSide===1?'стороне +X':'стороне −X'):useful?clean[useful.state]+' · счёт не меняется':'Без начисления';
    const details=r.serveLog.length?r.serveLog.map(o=>(o.attempt?'Попытка '+o.attempt+': ':'')+clean[o.state]+' ('+o.detail+')').join(' → '):r.decision?.reason||r.hints.at(-1)?.label||r.abstention||'—';
    const row=document.createElement('tr');
    for(const z of [label,verdict,details]){const cell=document.createElement('td');cell.textContent=z;row.appendChild(cell);}
    body.appendChild(row);
   }
 }
 picker.addEventListener('change',run);$('v9Run').addEventListener('click',run);
 picker.value='own';run();
})();
