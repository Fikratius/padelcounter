/* Reference labels are never inputs to scorer16. One award per witnessed rally.
   A known-but-unresolved rally freezes verified score; no guessing past gaps. */
function scorer16(rallies,{target=2,rule='advantage',matchId,initial=null}={}){
 const state=initial?snapshot(initial):newScore(target,rule), rows=[];
 let fault=null, last=-Infinity; const ids=new Map();
 if(typeof matchId!=='string'||!matchId.trim()||!['advantage','golden'].includes(rule))throw Error('Missing match identity or invalid rule');
 for(const r of rallies){
  if(typeof r?.id!=='string'||!r.id||!Number.isFinite(r.closedAt)||r.matchId!==matchId)throw Error('Invalid rally envelope');
  if(ids.has(r.id)){
   const old=ids.get(r.id);
   if(JSON.stringify(old)!==JSON.stringify(r)&&!fault)fault='Повтор ID с другим содержанием';
   rows.push({id:r.id,closedAt:r.closedAt,status:'duplicate',assigned:false,score:snapshot(state)});
   continue;
  }
  if(r.closedAt<last)throw Error('Rallies are not chronological');
  last=r.closedAt;ids.set(r.id,r);let status='open',assigned=false,team=null;
  const candidate=(r.evidence??[]).filter(o=>o?.confirmed===true&&[-1,1].includes(o.side)&&
   Number.isFinite(o.readyAt)&&o.readyAt<=r.closedAt&&o.readyAt>=r.startedAt);
  if(r.phase==='no_point'){
   if(candidate.length&&!fault)fault='Подтверждённый сигнал вне розыгрыша';
   status=fault?'frozen':'no_point';
  } else if(r.phase!=='complete'){
   if(r.phase==='unknown'&&!fault)fault='Окончание розыгрыша не подтверждено';
   status=fault?'frozen':'open';
  } else if(fault)status='frozen';
  else if(state.winner!==null){fault='Новый розыгрыш после окончания матча';status='frozen';}
  else if(candidate.length===0){fault='Пропущенное решение';status='review';}
  else if(new Set(candidate.map(o=>o.side)).size!==1){fault='Противоречащие друг другу сигналы';status='review';}
  else if(![0,1].includes(r.nearTeam)||r.mapConfirmed!==true){fault='Не подтверждено, какие команды на половинах';status='review';}
  else {
   team=candidate[0].side===-1?r.nearTeam:1-r.nearTeam;
   applyPoint(state,team);status='applied';assigned=true;
  }
  rows.push({id:r.id,closedAt:r.closedAt,status,assigned,team,score:snapshot(state)});
 }
 return {matchId,rows,fault,score:snapshot(state)};
}
/* Compare separately, after decisions have been logged. Match/clock matching
   is a hard precondition, not inferred from a similar final score. */
function compareOfficial16(optical,official,{early=.12,late=1.5}={}){
 if(!optical||!official||optical.matchId!==official.matchId||optical.clockId!==official.clockId)
  throw Error('Different match or clock: comparison invalid');
 if(official.complete!==true||!Array.isArray(official.points)||!Array.isArray(optical.events))
  throw Error('Incomplete independent point log');
 const used=new Set(),review=new Set(),rows=[];
 const es=optical.events, ps=official.points;
 if(!Number.isFinite(early)||early<0||!Number.isFinite(late)||late<0)throw Error('Invalid clock tolerance');
 if(es.some((e,i)=>![0,1].includes(e.team)||!Number.isFinite(e.t)||(i&&e.t<es[i-1].t))||
    ps.some((p,i)=>![0,1].includes(p.team)||!Number.isFinite(p.t)||(i&&p.t<=ps[i-1].t)))
  throw Error('Invalid event or point log');
 for(let i=0;i<ps.length;i++){
   const p=ps[i], near=[];
   for(let j=0;j<es.length;j++)if(es[j].t>=p.t-early&&es[j].t<=p.t+late)near.push(j);
   if(near.length===0){rows.push({official:p,status:'missed'});continue;}
   const overlap=near.some(j=>ps.some((q,k)=>k!==i&&es[j].t>=q.t-early&&es[j].t<=q.t+late));
   if(overlap||near.length!==1){
    near.forEach(j=>review.add(j));rows.push({official:p,status:'ambiguous',candidates:near.length});continue;
   }
   const j=near[0], e=es[j];used.add(j);
   rows.push({official:p,optical:e,status:e.team===p.team?'correct':'wrong',latency:e.t-p.t});
 }
 const extras=es.filter((e,j)=>!used.has(j)&&!review.has(j));
 const counts=Object.fromEntries(['correct','wrong','missed','ambiguous'].map(k=>[k,rows.filter(r=>r.status===k).length]));
 return {matchId:official.matchId,counts:{...counts,extra:extras.length},rows,extras,pass:counts.correct===ps.length&&extras.length===0};
}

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
  $('sw16Output').textContent=Object.entries(r.counts).map(([k,n])=>namesCompare[k]+': '+n).join(' · ')+(r.firstDifference?' · Первое расхождение: '+r.firstDifference.t.toFixed(2)+' с ('+namesCompare[r.firstDifference.status]+') · До него совпало: '+r.verifiedPrefix:' · Все очки совпали');
  for(const z of r.rows)cells(tb,[z.official.t,z.official.team,z.optical?.team??'—',namesCompare[z.status]]);
  for(const z of r.extras)cells(tb,[z.t,'—',z.team,namesCompare.extra]);
 }
 $('sw16Compare').addEventListener('click',async()=>{
   try{
    const a=$('sw16Ref').files?.[0],b=$('sw16Opt').files?.[0];if(!a||!b)throw Error('Нужны оба журнала');
    const [r,o]=await Promise.all([a.text(),b.text()]);present(compareScore17(JSON.parse(o),JSON.parse(r)));
   }catch(e){$('sw16Diff').replaceChildren();$('sw16Output').textContent='Сверка не выполнена: '+String(e.message);}
 });
 $('sw16Export').addEventListener('click',()=>{const a=document.createElement('a'),u=URL.createObjectURL(new Blob([JSON.stringify(d,null,2)],{type:'application/json'}));a.href=u;a.download='SWOOSH-independent-score-audit.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),400);});
})();
