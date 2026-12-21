<!doctype html>
<html lang="ru"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SWOOSH · PARI Padel · Гейм под лентой</title>
<style>
:root{color-scheme:dark;--base:#0d1519;--panel:#172328;--border:#2e4148;--type:#edf3f1;--sub:#aac0c6;--lime:#cafa7d;--aqua:#63d5d4;--amber:#ffbc77}
*{box-sizing:border-box}
body{margin:0;color:var(--type);background:var(--base);font:14px/1.42 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1200px,96vw);margin:auto;padding:16px 0 32px}
h1,h2,p{margin:0}h1{font-size:clamp(17px,2.1vw,25px);font-weight:620;letter-spacing:-.4px}h2{font-size:16px;font-weight:600}
header,.info,.bar,.line,.split{display:flex;align-items:center;gap:8px;justify-content:space-between}
header,.line,.bar{flex-wrap:wrap}
.logo{color:var(--lime);font-weight:800;font-size:12px;letter-spacing:1.9px;white-space:nowrap;margin-right:8px}
p,small,summary,label,.keys,.note,.muted,.info span{color:var(--sub)}
p{font-size:13px}small,.keys,.note,label,.info{font-size:12px}summary{cursor:pointer;font-size:14px;font-weight:500}
.chip{color:var(--lime);font-weight:650;font-size:15px}
.dual{display:grid;grid-template-columns:45fr 55fr;gap:10px;margin-top:12px}
.wall{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.panel,.card,.controls,details,.list{background:var(--panel);border-radius:11px;border:1px solid var(--border);overflow:hidden}
.panel{display:flex;flex-direction:column;justify-content:space-between}
.card{position:relative;min-width:0}
.card.focus{border-color:var(--lime)}
.info{padding:5px 10px;gap:4px;line-height:19px}
.info b{color:var(--lime);font-size:14px;margin-right:6px}.info strong{font-weight:580}
canvas,video{display:block;width:100%;height:auto}.card canvas{aspect-ratio:8/5}video{aspect-ratio:16/9;background:#080e10}
.display{display:grid;grid-template-columns:1fr 1fr;gap:5px;padding:8px 14px}
.display b{font-size:21px;display:block;font-weight:620}
.display div+div{padding-left:12px;border-left:1px solid var(--border)}
.ac{color:var(--lime)}.or{color:var(--amber)}.blue{color:var(--aqua)}
.controls{padding:9px 13px;margin:9px 0 14px}
button,select{background:#26383e;border:1px solid #3b5055;color:var(--type);font:inherit;font-weight:500;cursor:pointer;border-radius:8px;padding:5px 10px}
button:hover,select:hover{background:#334b52}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--aqua);outline-offset:2px}
#play{background:var(--lime);border-color:var(--lime);color:#18231f;font-weight:650;min-width:99px}
#time{font-size:17px;font-family:ui-monospace,Menlo,monospace}
input{cursor:pointer;accent-color:var(--lime)}#scrub{display:block;width:100%;margin:1px 0 2px;padding:0}
#coverage{width:100%;height:19px;display:block;margin-top:7px;cursor:pointer}
.toggle{display:flex;align-items:center;gap:3px}
.list{margin:7px 0}
.grid{display:grid;width:100%;text-align:left;align-items:center;gap:10px;grid-template-columns:.37fr 1.65fr 3.2fr 1.5fr 1.8fr 1.6fr}
.label{padding:6px 12px;color:var(--sub);font-size:12px}
.point{background:transparent;border:none;border-top:1px solid var(--border);border-radius:0;padding:7px 12px;font-size:13px}
.point.active{background:#223c3b;box-shadow:inset 3px 0 var(--lime)}
.point b{font-size:15px;font-weight:620}
.point small{display:block}.point strong{font-weight:560}
#explanation{min-height:20px}
details{margin-top:10px;padding:10px 14px}details[open] p{margin:8px 0}
@media(min-width:1000px) and (max-height:850px){main{width:min(98vw,calc(129vh + 47px));padding-top:8px}.info{padding:4px 7px}.dual{margin-top:7px}.controls{margin:6px 0 9px;padding:6px 10px}.display b{font-size:17px}.display{padding:5px 10px}.point{padding:5px 10px}.label{padding:4px 10px}}
@media(max-width:980px){.info{font-size:11px;padding:4px 6px}.keys{display:none}.dual{grid-template-columns:42fr 58fr;gap:5px}.wall{gap:4px}.display b{font-size:16px}.grid{gap:7px;grid-template-columns:.28fr 1.5fr 2.45fr 1.5fr 1.5fr 1.3fr}.display{padding:5px 8px}.info b{font-size:12px}}
@media(max-width:780px){.dual{display:flex;flex-direction:column}.panel{display:grid;grid-template-columns:2fr 1fr}.panel .info{grid-column:1/3}.display{grid-template-columns:1fr;align-content:center}.display div+div{padding:0;border:0}.bar{gap:6px}.grid{grid-template-columns:.25fr 1.4fr 2.3fr 1.2fr 1.45fr 1.4fr;font-size:12px}.point b{font-size:13px}small,.info{font-size:11px}.point,.label{padding:5px 7px}.logo{display:block}.card .info{flex-wrap:wrap;line-height:13px;min-height:37px}.point small{font-size:10px}}
@media(max-width:580px){.card .info{flex-direction:column;align-items:flex-start}.label{display:none}.point{grid-template-columns:.4fr 1.5fr 1.6fr 1.8fr;gap:3px}.point span:nth-child(3){grid-column:2/5;grid-row:2}.point span:nth-child(3) small{display:inline;padding-left:6px}.point span:nth-child(4){display:none}.point span:nth-child(5):before,.point span:nth-child(6):before{content:'SWOOSH';color:var(--sub);font-size:10px;display:block}.point span:nth-child(6):before{content:'Табло'}#time{font-size:14px}#play{min-width:80px}.bar button,.bar select{padding:5px 7px;font-size:12px}.split{gap:4px}.toggle{font-size:11px}.display b{font-size:14px}}
</style></head>
<body><main>
<header><h1><span class="logo">SWOOSH</span> PARI Padel · гейм 2.5</h1><div class="chip" id="result"></div></header>
<p>Четыре ракурса под лентой рассчитаны по одной записи с торца корта. Это оценочный прогон на гейме, который использовали при разработке.</p>
<div class="dual">
<section class="panel">
<div class="info"><strong>Запись с торца · табло закрыто</strong><span id="spec"></span></div>
<video id="film" aria-label="Исходный гейм" preload="auto" muted playsinline></video>
<div class="display">
<div><small>SWOOSH · оценка</small><b class="ac" id="live"></b></div>
<div><small>Журнал табло · очки</small><b class="blue" id="ref"></b></div>
</div>
</section>
<div class="wall"><aside hidden></aside></div>
</div>
<section class="controls">
<div class="bar">
<div class="split"><button id="play">▶ Пуск</button><button id="back" title="Предыдущий кадр" aria-label="Предыдущий кадр">◀</button><button id="next" title="Следующий кадр" aria-label="Следующий кадр">▶</button>
<select id="speed" aria-label="Скорость воспроизведения"><option value=".25">0,25×</option><option value=".5" selected>0,5×</option><option value="1">1×</option><option value="2">2×</option></select></div>
<b id="time"></b>
<div class="split"><label class="toggle"><input checked type="checkbox" id="ground"> Гипотеза 3D</label>
<label class="toggle"><input checked type="checkbox" id="overlay"> Нити сетки</label></div>
</div>
<canvas id="coverage" width="2200" height="38" aria-label="Видимость по кадрам"></canvas>
<input type="range" min="0" id="scrub" value="0" step="1" aria-label="Время записи">
<div class="line"><small id="start"></small><small id="status"></small><small id="end"></small></div>
</section>
<div class="line"><h2>По розыгрышам</h2><small>Нажмите на строку, чтобы увидеть концовку</small></div>
<div class="list"><div class="grid label"><span>№</span><span>Концовка</span><span>Версия SWOOSH</span><span>Победитель</span><span>Счёт SWOOSH</span><span>Табло</span></div><div id="points"></div></div>
<p id="explanation"></p>
<div class="line" style="margin-top:8px"><div class="split"><button id="serve">К началу</button><button id="review">Повтор концовки</button><button id="decision">К начислению</button></div><small class="or" id="limits"></small></div>
<details id="validation" open><summary>Табло в оригинале · проверка после расчёта</summary>
<div id="snapshots" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin-top:8px"></div>
<p>Верхняя строка соответствует ближней паре, нижняя — дальней. В таблице выше отсчёт геймов начинается с нуля. На записи счёт в сете меняется с 3:1 на 3:2.</p>
</details>
<details><summary>Как читать отчёт</summary>
<p>Зелёные кольца указывают на наблюдения в виртуальных камерах. Оранжевый пунктир показывает, где находилась бы проекция мяча по восстановленной траектории, если канал её не зарегистрировал. Объёмы игроков приближены цилиндрами. На полосе времени зелёным отмечено стерео, бирюзовым одна камера, оранжевым пропуски при наличии 3D, серым отсутствие координат.</p>
<p id="optics"></p>
<p>На видео показан фрагмент с исходной камеры. Табло закрыто до анализа. Времена в отчёте даны от начала матча. Под счётом показаны моменты его обновления в последовательном повторе и в отдельном журнале табло. Начало соответствует первой группе наблюдений возможной подачи. Момент концовки — гипотеза алгоритма. Журнал подтверждает последовательность очков, точное время и причину каждого контакта по нему проверить нельзя.</p>
<p>Исходная сцена реконструирована заранее. Результат относится к этому гейму, где все очки взяла одна команда. Официальное табло судьи не обновлялось.</p>
</details>
</main><script>
'use strict';
const data=/*DATA*/;
const {rows,cameras,opt,pred,check}=data;
const $=id=>document.getElementById(id);
const reasons={visible:'Мяч виден',no_source:'Нет исходной 3D',late_source:'3D опоздала',lost:'Потеря кадра',late:'Задержка канала',unknown_blockers:'Игроки неизвестны',fov:'Вне обзора',small:'Меньше '+String(opt.minDiameter).replace('.',',')+' px',rim:'Край корпуса',mesh:'Сетка',body:'Игрок',edge:'Граница кадра',glare:'Блик',smear:'Смаз',contrast:'Слабый контраст'};
/*RENDERER*/
const versions={
 net_approach_and_drop:['Падение у сетки','Мяч двигался к сетке и пошёл вниз со стороны ударивших. Короткий перелёт мог остаться за границей обзора.'],
 deep_seam_reversal:['Стык стекла и пола','Возможен удар сначала в заднее стекло. Порядок контактов с полом и стеклом неоднозначен.'],
 high_lateral_reversal:['Поворот у боковой стены','На снижении мяч резко меняет направление. Одна камера даёт слабую оценку глубины, возможна ошибка проекции.'],
 attack_then_apparent_reset:['Атака и перестроение','После отскока и короткого ответа игроки сменили расстановку. Алгоритм счёл розыгрыш законченным, хотя продолжение игры также возможно.']
};
const scores=check.rows,film=$('film');
function clock(t){
 const ms=Math.round(t*1000),pad=n=>String(n).padStart(2,'0');
 return [Math.floor(ms/3600000),Math.floor(ms/60000)%60,Math.floor(ms/1000)%60].map(pad).join(':')+','+String(ms%1000).padStart(3,'0');
}
function indexAt(t){
 let lo=0,hi=rows.length-1;
 while(lo<hi){const m=(lo+hi)>>1;if(rows[m][0]<t)lo=m+1;else hi=m}
 if(lo>0&&t-rows[lo-1][0]<rows[lo][0]-t)lo--;
 return lo;
}
function score(p,ref=false){
 if(!p)return '0:0';
 const g=ref?p.referenceGames:p.games,pts=ref?p.referencePoints:p.displayPoints;
 return g[0]+g[1]?'Гейм · '+g.join(':'):pts.join(':');
}
$('validation').hidden=!data.snaps.length;
for(const [t,file] of data.snaps){
 const box=document.createElement('div'),image=document.createElement('img');
 image.src='./'+file;image.alt='Табло '+clock(t);image.style.width='100%';
 box.textContent=clock(t);box.appendChild(image);$('snapshots').appendChild(box);
}
const low=pred.rallies.filter(p=>p.confidence==='low').length;
const fps=Math.round((rows.length-1)/(rows.at(-1)[0]-rows[0][0]));
$('result').textContent=check.correctStates+' из '+check.referencePoints+' · совпало с табло';
$('spec').textContent=fps+' кадров/с';
$('limits').textContent='Низкая уверенность в '+low+' из '+scores.length+' оценок';
$('optics').textContent='Один корпус под белой лентой, высота 760 мм, база 120 мм. Верхняя пара видит корт сквозь сетку, нижняя смотрит напрямую. Экспериментальный порог диаметра мяча '+String(opt.minDiameter).replace('.',',')+' пикселя. Из '+rows.length+' кадров в '+rows.filter(r=>r[1]).length+' есть исходная 3D-гипотеза. В '+rows.filter(r=>r[3].some(x=>x[0]==="visible")).length+' кадрах мяч увидела хотя бы одна камера.';
$('start').textContent=clock(rows[0][0]);$('end').textContent=clock(rows.at(-1)[0]);
$('scrub').max=rows.length-1;
const buttons=scores.map((p,i)=>{
 const b=document.createElement('button'),est=pred.rallies[i],weak=est.confidence==='low';
 b.className='grid point';
 b.innerHTML='<span>'+(i+1)+'</span><span>'+clock(p.t)+'<small>от '+clock(p.start)+'</small></span><span><strong>'+(versions[est.reason]?.[0]??'Оценка исхода')+'</strong><small class="'+(weak?'or':'muted')+'">'+(weak?'Низкая':'Средняя')+' уверенность</small></span><span>'+(p.winnerSide===1?'Дальняя':'Ближняя')+' пара</span><span><b class="ac">'+score(p)+'</b><small>'+clock(p.readyAt)+'</small></span><span><b class="blue">'+score(p,true)+'</b><small>'+clock(p.scoreUpdate)+'</small></span>';
 b.onclick=()=>seek(indexAt(p.t));
 $('points').appendChild(b);return b;
});
const colors=['#415058','#ffbc77','#63d5d4','#cafa7d'],strip=layer(2200,38),levels=new Uint8Array(2200);
rows.forEach((r,i)=>{
 const j=Math.floor(i*2200/rows.length);
 levels[j]=Math.max(levels[j],r[1]?1+r[3].filter(x=>x[0]==='visible').length:0);
});
levels.forEach((n,j)=>{strip.fillStyle=colors[n];strip.fillRect(j,12,1,25)});
for(const p of scores){
 const x=indexAt(p.t)*2199/(rows.length-1);
 ring(strip,x,6,6,'#edf3f1');
}
let current=0,selected=0,playing=false,raf=0,epoch=0,offset=0;
function paint(i){
 current=Math.max(0,Math.min(rows.length-1,i));
 const r=rows[current],t=r[0],n=r[3].filter(q=>q[0]==='visible').length;
 $('time').textContent=clock(t);$('scrub').value=String(current);
 $('live').textContent=score(scores.findLast(p=>p.readyAt<=t));
 $('ref').textContent=score(scores.findLast(p=>p.scoreUpdate<=t),true);
 $('status').textContent=n===2?'Стерео':n?'Одна камера':r[1]?'Мяч вне наблюдения':'Нет исходной 3D';
 $('status').style.color=colors[r[1]?n+1:0]||'#aac0c6';
 if(!r[1])$('status').style.color='#aac0c6';
 views.forEach((v,k)=>view(v,r,k));
 selected=Math.max(0,scores.findLastIndex(p=>p.start<=t));
 buttons.forEach((b,j)=>b.classList.toggle('active',j===selected));
 $('explanation').textContent='№ '+(selected+1)+' · '+(versions[pred.rallies[selected].reason]?.[1]??'Оценка по лучам модели.');
 const ctx=$('coverage').getContext('2d'),x=current*2199/(rows.length-1);
 ctx.clearRect(0,0,2200,38);ctx.drawImage(strip.canvas,0,0);
 line(ctx,[x,0],[x,38],'#162027',10);line(ctx,[x,0],[x,38],'#fff',5);
}
function pause(){
 playing=false;film.pause();cancelAnimationFrame(raf);$('play').textContent='▶ Пуск';
}
function sync(){if(film.readyState>=1)film.currentTime=Math.max(0,rows[current][0]-pred.start+.0002)}
function seek(i){pause();paint(i);sync()}
function loop(now){
 if(!playing)return;
 const t=film.readyState>=1&&!film.paused?pred.start+film.currentTime:offset+(now-epoch)/1000*Number($('speed').value);
 const i=indexAt(t);
 if(i!==current)paint(i);
 if(i>=rows.length-1||film.ended)pause();else raf=requestAnimationFrame(loop);
}
function toggle(){
 if(playing){pause();return}
 if(current===rows.length-1)seek(0);
 offset=rows[current][0];epoch=performance.now();playing=true;
 $('play').textContent='Ⅱ Пауза';film.playbackRate=Number($('speed').value);
 if(!film.error)film.play().catch(()=>{});
 raf=requestAnimationFrame(loop);
}
$('scrub').oninput=e=>seek(Number(e.target.value));
$('play').onclick=toggle;$('back').onclick=()=>seek(current-1);$('next').onclick=()=>seek(current+1);
$('speed').onchange=()=>{offset=rows[current][0];epoch=performance.now();film.playbackRate=Number($('speed').value)};
$('overlay').onchange=$('ground').onchange=()=>paint(current);
$('coverage').onclick=e=>{const box=e.target.getBoundingClientRect();seek(Math.round((e.clientX-box.left)/box.width*(rows.length-1)))};
$('serve').onclick=()=>seek(indexAt(scores[selected].start));
$('review').onclick=()=>{seek(indexAt(scores[selected].t-1));toggle()};
$('decision').onclick=()=>{let i=indexAt(scores[selected].readyAt);if(rows[i][0]<scores[selected].readyAt)i++;seek(i)};
document.addEventListener('keydown',e=>{
 if(e.altKey||e.ctrlKey||e.metaKey||e.target.tagName==='SELECT')return;
 if(e.code==='Space'){if(e.target.tagName==='BUTTON'||e.target.type==='checkbox')return;e.preventDefault();toggle()}
 if(e.code==='ArrowRight'||e.code==='ArrowLeft'){e.preventDefault();seek(current+(e.code==='ArrowRight'?1:-1)*(e.shiftKey?fps:1))}
});
film.onloadedmetadata=sync;
film.onerror=()=>{$('spec').textContent='Не найден primary.mp4'};
film.src='./primary.mp4';
buttons[0].onclick();
</script></body></html>
