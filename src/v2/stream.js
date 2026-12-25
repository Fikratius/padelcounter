(()=>{
 'use strict';
 const $=id=>document.getElementById('st'+id);
 const core=globalThis.SWOOSHCore;
 let cancel=false, saved=null;
 const clock=t=>[Math.floor(t/60),Math.floor(t%60)].map(x=>String(x).padStart(2,'0')).join(':');
 function paint(r){
  const b=r.board;
  for(const i of [0,1]){
   $('Point'+i).textContent=b.displayPoints[i];
   $('Set'+i).textContent=b.sets[i];
   $('Game'+i).textContent=b.games[i];
  }
  $('Sets').textContent=b.setScores.map(([a,b])=>a+'–'+b).join(' · ')||'–';
  $('Ends').textContent=b.endObserver.changes;
  $('Count').textContent=b.pointCount;
  $('Clock').textContent=clock(r.last??0);
  $('History').replaceChildren();
  for(const e of r.points.slice(-40)){
   const q=document.createElement('span');
   q.textContent=e.team?'B':'A';
   q.style.background=e.team?'#deb3f3':'#76dbea';
   q.title=clock(e.t)+' · '+q.textContent;
   $('History').appendChild(q);
  }
 }
 async function* fileLines(file){
  const reader=file.stream().pipeThrough(new TextDecoderStream()).getReader();
  let carry='',used=0;
  try{
   while(true){
    const {done,value}=await reader.read();
    if(done)break;
    used+=new TextEncoder().encode(value).length;
    $('Progress').value=used/file.size;
    const lines=(carry+value).split('\n');
    carry=lines.pop();
    if(carry.length>1048576)throw Error('Слишком длинная строка');
    for(const line of lines)if(line.trim())yield JSON.parse(line);
   }
   if(carry.trim())yield JSON.parse(carry);
  }finally{await reader.cancel();}
 }
 function* example(full){
  yield {schema:'swoosh-rays-v1',matchId:'synthetic',clockId:'seconds',fps:50,mountSide:full?-1:1,firstServerSide:-1,start:0};
  yield* core.simulateOpticalFrames({limit:full?216:6,quantum:.5,seed:full?1319:173,mountSide:full?-1:1});
 }
 async function play(source,total=0){
  if(!$('Stop').disabled)return;
  cancel=false;saved=null;
  for(const id of ['Short','Full','Import','Export'])$(id).disabled=true;
  $('Stop').disabled=false;$('Progress').value=0;
  $('Status').textContent='Читаю наблюдения…';
  let session,n=0,next=0;
  try{
   for await(const f of source){
    if(cancel)break;
    if(!session){session=core.createOpticalSession(f);paint(session.snapshot());continue;}
    session.push(f);
    if(++n%8===0&&performance.now()>=next){
     const s=session.snapshot();
     paint(s);
     if(total)$('Progress').value=Math.min(.999,n/total);
     $('Status').textContent=(total?'Симуляция':'Запись')+' · '+n.toLocaleString('ru')+' кадров · '+(s.board.status==='await_side_map'?'ожидание смены сторон':s.board.status==='review'?'требуется проверка':'идёт расчёт');
     await new Promise(resolve=>setTimeout(resolve,0));
     next=performance.now()+70;
    }
   }
   if(cancel){$('Status').textContent='Остановлено. На табло показан результат обработанной части.';return;}
   if(!session)throw Error('Файл пуст');
   saved=session.finish();paint(saved);$('Progress').value=1;
   const s=saved.board;
   $('Status').textContent=(total?'Симуляция · ':'Запись · ')+(saved.provisionalFinished?'Матч завершён по оценке движка.':
     s.status==='await_side_map'?'Нужны наблюдения игроков после перехода.':s.status==='review'?'Есть спорный розыгрыш. Счёт остановлен.':'Фрагмент обработан. Матч ещё не завершён.');
   $('Export').disabled=false;
  }catch(err){
   $('Status').textContent='Не удалось обработать запись. Проверьте формат и порядок кадров. '+String(err.message).slice(0,155);
  }finally{
   for(const id of ['Short','Full','Import'])$(id).disabled=false;
   $('Stop').disabled=true;
  }
 }
 $('Short').addEventListener('click',()=>play(example(false),1572));
 $('Full').addEventListener('click',()=>play(example(true),57994));
 $('Stop').addEventListener('click',()=>{cancel=true;});
 $('Import').addEventListener('click',()=>$('File').click());
 $('File').addEventListener('change',()=>{
  const file=$('File').files[0];$('File').value='';
  if(file)return play(fileLines(file));
 });
 $('Export').addEventListener('click',()=>{
  if(!saved)return;
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(saved,null,2)],{type:'application/json'}));
  a.download='SWOOSH-score.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2500);
 });
})();
