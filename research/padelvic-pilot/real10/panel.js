(()=>{
 const $=s=>document.getElementById(s), d=JSON.parse($('real10Data').textContent);
 const src=JSON.parse($('pvData').textContent), loaded={}, current=$('r10Point');
 const fmt=t=>String(Math.floor(t/60)).padStart(2,'0')+':'+(t%60).toFixed(2).padStart(5,'0');
 const pair=x=>x===1?'дальней паре':x===-1?'ближней паре':'';
 const result=x=>x?.decision?'+1 '+pair(x.decision.winnerSide):x?'Без решения':'Не оценивалось';
 function manual(r){const x=d.reference[String(r.id)];return x?.winner?pair(x.winner)+' · '+x.reason:(x?.reason||'Не сверено');}
 for(const r of d.replay){
   const opt=document.createElement('option'); opt.value=r.id; opt.textContent='№'+r.id+' · '+fmt(r.startframe/50)+'–'+fmt(r.endframe/50);
   current.appendChild(opt);
   const tr=document.createElement('tr');
   for(const text of [opt.textContent,result(r.native),result(r.virtual.mesh),manual(r)]){const td=document.createElement('td');td.textContent=text;tr.appendChild(td);}
   $('r10Rows').appendChild(tr);
 }
 const n=d.replay.filter(x=>x.native.decision).length;
 $('r10Badge').textContent=d.replay.length+' игровых отрезков · '+n+' автоматических решений';
 const checked=d.replay.filter(x=>d.reference[String(x.id)]?.winner);
 const verified=checked.filter(x=>x.native.decision?.winnerSide===d.reference[String(x.id)].winner).length;
 const wrong=checked.filter(x=>x.native.decision&&x.native.decision.winnerSide!==d.reference[String(x.id)].winner).length;
 $('r10ManualSummary').textContent='Отдельная ручная сверка: '+checked.length+' концовок. Совпало: '+verified+' · ошибка: '+wrong+' · без решения: '+(checked.length-verified-wrong)+'. Счёт матча не восстановлен.';
 current.value='2';
 function selected(){return d.replay.find(x=>x.id===Number(current.value))??d.replay[0];}
 function render(recompute=false){
   const r=selected(),x=d.reference[String(r.id)], step=50/r.rate;
   let verdict=r.native,rebuildCount=r.nativePoints;
   if(recompute){
     const rows=(r.id<=20?src.tracks:d.extraTracks??[]).filter(q=>q.frame>=r.startframe&&q.frame<=r.endframe);
     const nativeTrack=nativeRebuild10(rows,d.calibration), frames=[];
     for(let f=r.startframe+(step===2?r.startframe%2:0);f<=r.endframe;f+=step)frames.push({t:f/50,observations:[]});
     verdict=refereeObservationOnly(frames,[],{nativeTrack});
     rebuildCount=nativeTrack.length;
   }
   $('r10Headline').textContent='Отрезок №'+r.id+' · Panasonic + GoPro: '+result(verdict);
   $('r10Detail').textContent=(verdict.decision?verdict.decision.reason+' · решение в '+fmt(verdict.decision.readyAt)+'. ':'')+
     'Кандидаты 3D из реальных ракурсов: '+rebuildCount+'. Модель SWOOSH под лентой: '+result(r.virtual.mesh)+
     '. Ручная сверка: '+manual(r)+'.';
 }
 function seek(){
   const r=selected(),t=Math.max(0,(d.reference[String(r.id)]?.t??r.native.decision?.t??r.endframe/50)-1.0);
   let count=0;
   for(const cam of ['A','B']){
     const v=$('r10Video'+cam);
     if(!loaded[cam]||!Number.isFinite(v.duration))continue;
     v.pause();v.currentTime=Math.max(0,Math.min(v.duration-.02,t+(cam==='B'&&r.rate===50?.02:0)));count++;
   }
   $('r10VideoMsg').textContent=count?'Перемотано к '+fmt(t)+'.':'Таймкод концовки: около '+fmt(t+1)+'. Чтобы перемотать, выбери исходный файл.';
 }
 for(const cam of ['A','B']){
   const file=$('r10File'+cam),video=$('r10Video'+cam);
   file.addEventListener('change',()=>{
     const f=file.files?.[0];if(!f)return;
     if(loaded[cam])URL.revokeObjectURL(loaded[cam]);
     loaded[cam]=URL.createObjectURL(f); video.src=loaded[cam];video.load();
   });
   video.addEventListener('loadedmetadata',seek);
   video.addEventListener('error',()=>{$('r10VideoMsg').textContent='Не удалось прочитать видео. Выбери оригинальный MP4 Panasonic или GoPro.';});
 }
 current.addEventListener('change',()=>render());
 $('r10Verify').addEventListener('click',()=>render(true));
 $('r10Seek').addEventListener('click',seek);
 $('r10Export').addEventListener('click',()=>{
   const out={source:'https://github.com/UPC-ViRVIG/PadelVic',gamesNotReconstructed:true,rows:d.replay,unfedManualReference:d.reference};
   const a=document.createElement('a'),u=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{type:'application/json'}));
   a.href=u;a.download='SWOOSH-PadelVic-real-match-audit.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),400);
 });
 render();
})();
