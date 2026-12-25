"""python3 tools/build-wpt-view.py --output SWOOSH-WPT.html  (offline, standard library only)"""
import argparse
import json
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / 'benchmark/wpt_rallies/audit.json'
KINDS = {'correct', 'wrong', 'unknown', 'unmatched', 'gap', 'skip', 'missing'}


def build(audit):
    if (audit.get('fps') != 30 or audit.get('frames') != 53953 or
            not isinstance(audit.get('rows'), list) or not audit['rows']):
        raise ValueError('expected an annotated FinalM replay')
    for row in audit['rows']:
        if row['kind'] not in KINDS:
            raise ValueError('unknown comparison status')
        for key in ('reference', 'nearTeam', 'winner'):
            v = row.get(key)
            if v is not None and (type(v) is not int or v not in (0, 1)):
                raise ValueError('invalid team')
    embedded = json.dumps(audit, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    return HTML.replace('__SOURCE__', embedded.replace('<', r'\u003c'))


HTML = r'''<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; media-src blob:; base-uri 'none'; form-action 'none'">
<title>SWOOSH · Разбор финала WPT Barcelona</title>
<style>
:root{color-scheme:dark;--bg:#091612;--panel:#10221e;--border:#294039;--text:#f2f7f2;--muted:#a6bdb5;--lime:#d0fa65;--correct:#65e3b2;--wrong:#ff947f;--unknown:#ffcf78;--gap:#bcadfa;--unmatched:#93bdf9;--missing:#fdabcf;--skip:#94a49e}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
button,input,select{font:inherit;color:inherit}
button,select{cursor:pointer;border:1px solid var(--border);background:var(--panel);border-radius:8px;padding:7px 12px}
button:hover:not(:disabled),select:hover{border-color:var(--muted)}
button:disabled{opacity:.42;cursor:default}
:focus-visible{outline:3px solid var(--lime);outline-offset:2px}
header{border-bottom:1px solid var(--border)}
header>div,main{max-width:1420px;margin:auto;padding:0 clamp(16px,4vw,64px)}
header>div,.line,.brand,.nav,.compare{display:flex;align-items:center;gap:12px}
header>div,.line{justify-content:space-between}
header>div{height:68px}
.brand{font-weight:900;font-size:20px;letter-spacing:-.7px;font-style:italic}
.brand svg{width:36px;color:var(--lime)}
.tag,.cap{font-size:11px;letter-spacing:.12em;font-weight:700;text-transform:uppercase;color:var(--muted)}
.tag{padding:5px 9px;border:1px solid #536946;border-radius:6px;color:var(--lime)}
h1,h2,p{margin:0}h1{font-size:clamp(25px,3vw,39px);letter-spacing:-.04em;line-height:1.12;margin:6px 0 12px}
h2{font-size:18px;letter-spacing:-.02em}
.intro{margin:26px 0 21px}
p,small,.note{color:var(--muted)}
.intro p{max-width:950px;font-size:14px}
.numbers{display:grid;grid-template-columns:repeat(4,1fr);border-block:1px solid var(--border);padding:16px 0;margin-bottom:21px}
.numbers>div{padding:0 20px;border-left:1px solid var(--border)}
.numbers>div:first-child{padding-left:0;border:none}
.numbers b{display:block;font-size:clamp(23px,2.5vw,33px);letter-spacing:-.035em;line-height:1.25}
.numbers small{font-size:13px}
#filters{display:flex;gap:6px;flex-wrap:wrap;margin:0 0 15px}
#filters button{font-size:13px;border-radius:20px;display:flex;align-items:center;gap:8px;padding:6px 11px}
#filters button[aria-pressed=true]{background:#e1efe7;color:#122b24;border-color:#e1efe7}
#filters i,.pill:before,.team:before{background:var(--ink);border-radius:50%;width:8px;height:8px;display:inline-block;content:'';flex:none}
#filters [aria-pressed=true] i{box-shadow:0 0 0 1px #17282055}
#filters b{opacity:.8}
#timeline{display:flex;gap:3px;padding:6px 3px;overflow:auto}
#timeline button{flex:1;min-width:6px;border:none;border-radius:3px;background:var(--ink);height:29px;padding:0}
#timeline button[aria-current=true],#timeline button:hover{outline:2px solid white;outline-offset:1px}
#timeline button.dim{opacity:.16}
.axis{font-size:12px;color:var(--muted);margin:3px 0 20px}
.layout{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(385px,1fr);align-items:start;gap:18px}
.panel{background:var(--panel);border:1px solid var(--border);border-radius:16px;overflow:hidden}
.top{padding:16px 18px}
.scroll{max-height:540px;overflow:auto;scrollbar-color:#44665a var(--panel)}
table{width:100%;border-spacing:0;white-space:nowrap;text-align:left;font-size:13px}
th{position:sticky;top:0;z-index:1;background:#1b332d;font-weight:500;color:#ccddd6;font-size:12px}
td,th{padding:11px 12px}
td:first-child,th:first-child{padding-left:18px;color:var(--muted)}
td{border-bottom:1px solid var(--border)}
tr[data-index]{cursor:pointer}
tr[data-index]:hover{background:#1b352e}
tr[aria-selected=true]{background:#293f30;box-shadow:inset 3px 0 var(--lime)}
tr[aria-selected=true] td:first-child{color:var(--lime)}
.pill,.team{display:inline-flex;align-items:center;gap:7px}
.pill{color:var(--ink);font-weight:600;font-size:13px}
.team:before{height:10px;width:10px;border-radius:3px;box-shadow:0 0 0 1px #fbffff48}
.detail{padding:18px}
.nav{gap:6px}
.nav button{font-size:18px;line-height:1;padding:8px 11px}
.compare{align-items:stretch;margin:16px 0}
.compare>div{flex:1;display:flex;gap:4px;flex-direction:column}
.compare>div+div{border-left:1px solid var(--border);padding-left:18px}
.compare strong{font-size:clamp(17px,1.8vw,24px);font-weight:640;letter-spacing:-.03em}
#state{border-block:1px solid var(--border);padding:11px 0;display:flex;flex-wrap:wrap;gap:5px 14px;justify-content:space-between}
#score{white-space:pre-wrap;font-size:14px}
.stats{display:grid;grid-template-columns:1fr 1fr;gap:6px 16px;padding:12px 0;font-size:13px}
.stats p{font-size:12px}
#explain{font-size:13px;min-height:42px}
.media{border-top:1px solid var(--border);padding:16px 18px 18px;background:#0e1c19}
.media button,.media label{font-size:13px}
.media label{display:inline-block;padding:9px 13px;border-radius:8px;cursor:pointer;color:#162a18;font-weight:650;background:var(--lime)}
.media label:focus-within{outline:2px solid white;outline-offset:3px}
#file{width:1px;height:1px;position:absolute;opacity:0}
#video{width:100%;max-height:360px;margin:12px 0 0;background:black;border-radius:8px}
#status{font-size:12px;overflow-wrap:anywhere;margin-top:10px}
footer{padding:24px 0 32px;font-size:12px;color:var(--muted);overflow-wrap:anywhere}
footer summary{cursor:pointer}
@media(max-width:1070px){.layout{grid-template-columns:minmax(0,1.18fr) minmax(340px,1fr)}td,th{padding:10px 8px}}
@media(max-width:940px){.layout{grid-template-columns:1fr}.detailBox{grid-row:1}.scroll{max-height:400px}.numbers>div{padding:0 10px}.media .line{flex-wrap:wrap}.axis{margin-bottom:12px}#explain{min-height:0}}
@media(max-width:620px){body{font-size:14px}.numbers{grid-template-columns:1fr 1fr;gap:14px 0}.numbers>div:nth-child(odd){padding-left:0;border:none}.tag{font-size:9px}.brand{font-size:17px;gap:6px}.brand svg{width:26px}header>div{height:58px}.intro{margin:20px 0 16px}.numbers small{font-size:12px}.axis span:nth-child(2){display:none}.top,.detail,.media{padding:14px}#timeline{gap:2px;flex-wrap:wrap}#timeline button{flex:1 0 8px;min-width:8px;max-width:14px;height:18px}#filters button{font-size:12px;padding:6px 9px}.compare{gap:8px}.compare>div+div{padding-left:10px}.stats{gap:7px}th,td{font-size:12px}}
</style>
</head>
<body>
<header><div><div class="brand"><svg viewBox="0 0 36 30" aria-hidden="true"><rect x="2" y="3" width="32" height="24" rx="3" fill="none" stroke="currentColor" stroke-width="2"/><path d="M18 4v22M9 3v24M27 3v24M9 15h18" stroke="currentColor" stroke-width="1.5"/><circle cx="24" cy="10" r="3.5" fill="currentColor"/></svg> SWOOSH</div><span class="tag">Разбор эксперимента</span></div></header>
<main>
<div class="intro"><div class="cap">WPT Barcelona 2022 · Мужской финал</div>
<h1>Кто выиграл розыгрыш</h1>
<p>В первом гейме совпали все пять очков. При счёте 1–0 SWOOSH приостановил подсчёт из-за неоднозначного повтора расстановки. Дальше сравниваются прогнозы по отдельным эпизодам. Запись смонтирована, модель дорабатывалась на этой игре.</p></div>
<div class="numbers" id="numbers"></div>
<div id="filters" aria-label="Отбор по результату"></div>
<div id="timeline" aria-label="Последовательность эпизодов"></div>
<div class="axis line"><span>Начало</span><span>Одна метка на эпизод · Переход клавишами ← и →</span><span id="duration"></span></div>
<div class="layout">
<section class="panel">
<div class="line top"><h2>Журнал эпизодов</h2><small id="shown"></small></div>
<div class="scroll" id="list"><table><thead><tr><th>№</th><th>Время</th><th>SWOOSH</th><th>По табло</th><th>Результат</th></tr></thead><tbody id="rows"></tbody></table></div>
</section>
<section class="panel detailBox">
<div class="detail" aria-live="polite"><div class="line"><h2 id="title"></h2><div class="nav">
<button id="prev" aria-label="Предыдущий эпизод">←</button><button id="next" aria-label="Следующий эпизод">→</button></div></div>
<div id="verdict"></div>
<div class="compare"><div><span class="cap">Прогноз SWOOSH</span><strong id="prediction"></strong></div><div><span class="cap">По табло</span><strong id="truth"></strong></div></div>
<div id="state"><small>Счёт на экране</small><span id="score"></span></div>
<div class="stats"><div><p>Ближняя пара</p><span id="near"></span></div><div><p>Наблюдения мяча</p><span id="ball"></span></div><div><p>Время эпизода</p><span id="range"></span></div><div><p>Кадр границы</p><span id="frame"></span></div></div>
<p id="explain"></p></div>
<div class="media">
<div class="line"><label><input type="file" id="file" accept="video/mp4,.mp4">Выбрать запись WPT</label><button id="seek" disabled>К концу эпизода</button></div>
<video controls playsinline preload="metadata" id="video" hidden></video>
<p id="status" role="status"></p></div></section>
</div>
<footer>Граница эпизода определяется по монтажной склейке. Время удара и момент присуждения очка могут отличаться. Голубой маркер обозначает LEB/GAL, чёрный — DIN/CHI. <details><summary>Об исходном файле</summary><span id="source"></span></details></footer>
</main>
<script type="application/json" id="audit">__SOURCE__</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const data=JSON.parse($('audit').textContent), rows=data.rows, fps=data.fps;
const names={correct:'Совпадение',wrong:'Ошибка',unknown:'Нет решения',unmatched:'Без сверки',gap:'Разрыв',skip:'Исключено',missing:'Пропуск'};
const details={
 correct:'Прогноз победителя совпал с изменением счёта на экране.',
 wrong:'Модель выбрала другую пару. Сверьте движение мяча перед склейкой и момент смены табло.',
 unknown:'По доступным наблюдениям модель не выбрала победителя.',
 unmatched:'Не удалось сопоставить эпизод с одним изменением табло.',
 gap:'Разрыв записи или скачок счёта не позволяет подтвердить одно очко.',
 skip:'Фрагмент исключён из сравнения. Монтажная склейка сама по себе не подтверждает очко.',
 missing:'Для зафиксированного изменения табло не найден соответствующий эпизод.'
};
const formatTime=frames=>{
 if(!Number.isFinite(frames)) return '—';
 const t=Math.round(frames*10/fps);
 return Math.floor(t/600)+':'+String(Math.floor(t/10)%60).padStart(2,'0')+','+t%10;
};
const numTeam=x=>x===0||x===1;
function team(node,code,unknown='—'){
 node.textContent='';
 if(!numTeam(code)){node.textContent=unknown;return}
 const s=document.createElement('span');
 s.className='team';
 s.style.setProperty('--ink',code?'#090b0e':'#75d7ff');
 s.textContent=code?'DIN/CHI':'LEB/GAL';
 node.appendChild(s);
}
function paint(node,kind){
 node.style.setProperty('--ink','var(--'+kind+')');
}
function pill(node,kind){
 const span=document.createElement('span');span.className='pill';
 paint(span,kind);span.textContent=names[kind];node.replaceChildren(span);
}
const counts=Object.fromEntries(Object.keys(names).map(k=>[k,rows.filter(r=>r.kind===k).length]));
const total=rows.filter(r=>numTeam(r.reference)).length;
for(const [value,subtitle,color] of [[total,'Очков с известным победителем','text'],[counts.correct,'Совпало с табло','correct'],[counts.wrong,'Выбрана другая пара','wrong'],[data.comparisons.sequence.proposalsWithoutPoint,'Прогноза без однозначной сверки','unknown']]){
 const e=document.createElement('div'), b=document.createElement('b'), s=document.createElement('small');
 b.textContent=value;b.style.color='var(--'+color+')';s.textContent=subtitle;e.append(b,s);$('numbers').append(e);
}
$('duration').textContent=formatTime(data.frames);
$('source').textContent='1920 × 1080 · '+fps+' кадров/с · '+data.frames+' кадров · SHA-256 '+data.videoSha256;
let current=0,visible=[],ready=false;
function select(i,follow=true){
 current=i;
 const r=rows[i], pos=visible.indexOf(i);
 $('prev').disabled=pos<=0;$('next').disabled=pos+1>=visible.length;
 $('title').textContent='Эпизод '+(i+1);
 pill($('verdict'),r.kind);
 team($('prediction'),r.winner,'Нет решения');team($('truth'),r.reference,'Нет данных');
 team($('near'),r.nearTeam,'Не определена');
 $('score').textContent=r.before!=null&&r.after!=null?r.before+' → '+r.after:'—';
 $('ball').textContent=Number.isFinite(r.observed)?r.observed+' за последние 1,5 с':'—';
 $('range').textContent=r.start==null?formatTime(r.end):formatTime(r.start)+' – '+formatTime(r.end);
 $('frame').textContent=r.end??'—';
 const note=r.skipReason==='possible_retry'?'Вероятная повторная подача. Пары снова заняли практически те же позиции.':
   r.skipReason==='cutaway'?'Вставка крупного плана. Поле не видно.':
   r.kind==='gap'?'Табло изменилось сразу на два очка. Победителя конкретного розыгрыша подтвердить нельзя.':details[r.kind];
 const state=r.experimentalScore?' Предварительный счёт SWOOSH после этого очка — '+r.experimentalScore+'.':
    r.end===data.blockedBy.end?' Здесь остановился непрерывный подсчёт.':' Общий счёт приостановлен.';
 const revision=r.motionWinner!=null?' Прогноз пересмотрен с учётом смены сторон.':'';
 $('explain').textContent=note+revision+(r.skip?'':state);
 for(const el of $('timeline').children)el.setAttribute('aria-current',String(+el.dataset.index===i));
 for(const tr of $('rows').children)tr.setAttribute('aria-selected',String(+tr.dataset.index===i));
 const tr=$('rows').children[pos], list=$('list');
 if(tr){
  const box=tr.getBoundingClientRect(), panel=list.getBoundingClientRect();
  if(box.top<panel.top+40||box.bottom>panel.bottom)list.scrollTop+=box.top-panel.top-list.clientHeight/2;
 }
 $('seek').disabled=!ready||!Number.isFinite(r.end);
 if(follow)seek();
}
function draw(kind,preferred){
 visible=[];$('rows').replaceChildren();
 for(const b of $('filters').children)b.setAttribute('aria-pressed',String(b.dataset.kind===kind));
 rows.forEach((r,i)=>{
  const matches=kind==='all'||kind===r.kind;
  $('timeline').children[i].classList.toggle('dim',!matches);
  if(!matches)return;
  visible.push(i);
  const tr=document.createElement('tr');tr.dataset.index=i;tr.tabIndex=0;
  tr.insertCell().textContent=i+1;tr.insertCell().textContent=formatTime(r.end);
  team(tr.insertCell(),r.winner);team(tr.insertCell(),r.reference);pill(tr.insertCell(),r.kind);
  tr.onclick=()=>select(i);tr.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();select(i)}};
  $('rows').appendChild(tr);
 });
 $('shown').textContent=visible.length+' из '+rows.length;
 select(visible.includes(preferred)?preferred:visible[0]);
}
for(const kind of ['all',...Object.keys(names)]){
 if(counts[kind]===0)continue;
 const btn=document.createElement('button');btn.dataset.kind=kind;
 if(kind!=='all'){const dot=document.createElement('i');paint(dot,kind);btn.append(dot)}
 btn.append(kind==='all'?'Все':names[kind]);
 const n=document.createElement('b');n.textContent=counts[kind]??rows.length;btn.append(n);
 btn.onclick=()=>draw(kind);$('filters').appendChild(btn);
}
rows.forEach((r,i)=>{
 const btn=document.createElement('button');paint(btn,r.kind);btn.dataset.index=i;
 btn.title='Эпизод '+(i+1)+' · '+formatTime(r.end)+' · '+names[r.kind];
 btn.setAttribute('aria-label',btn.title);
 btn.onclick=()=>visible.includes(i)?select(i):draw('all',i);
 $('timeline').appendChild(btn);
});
function move(delta){
 const i=visible[visible.indexOf(current)+delta];if(i!==undefined)select(i);
}
$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);
document.addEventListener('keydown',e=>{
 if(e.altKey||e.metaKey||e.ctrlKey||e.target.matches('video,input,select'))return;
 if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();move(e.key==='ArrowRight'?1:-1)}
});
const video=$('video');
let url=null;
const expected='2022_BCN_FinalM_1.mp4';
$('status').textContent=expected+' · Файл остаётся на устройстве. Можно разбирать журнал без видео.';
function seek(){
 const r=rows[current];
 if(!ready)return;
 video.pause();
 if(Number.isFinite(r.end))video.currentTime=Math.max(0,(r.start??0)/fps,r.end/fps-3);
}
$('seek').onclick=seek;
$('file').onchange=e=>{
 const file=e.target.files[0];if(!file)return;
 e.target.value='';ready=false;$('seek').disabled=true;video.hidden=true;
 video.pause();if(url)URL.revokeObjectURL(url);
 $('status').textContent='Проверяю длину записи и размер кадра…';
 video.onloadedmetadata=()=>{
  if(video.videoWidth!==1920||video.videoHeight!==1080||!Number.isFinite(video.duration)||Math.abs(video.duration-data.frames/fps)>.08){
   $('status').textContent='Размер кадра или длительность отличаются от '+expected+'. Выберите исходное видео.';
   return;
  }
  ready=true;video.hidden=false;$('seek').disabled=!Number.isFinite(rows[current].end);
  $('status').textContent=(file.name===expected?'': 'Имя отличается от '+expected+'. ')+'Проверены размер и длительность. Контрольная сумма не проверялась.';
  seek();
 };
 video.onerror=()=>{ready=false;video.hidden=true;$('seek').disabled=true;$('status').textContent='Браузер не смог прочитать этот файл. Выберите '+expected+'.'};
 url=URL.createObjectURL(file);video.src=url;
};
window.addEventListener('pagehide',()=>{if(url)URL.revokeObjectURL(url)});
draw('all');
</script>
</body>
</html>'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    html = build(json.loads(SOURCE.read_text(encoding='utf-8')))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding='utf-8')
