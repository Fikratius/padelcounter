"""Standalone private PLAI replay. Only a matching local video can be decoded."""
import json
import math
import re

from .scorecard import build


REASONS = {
    'insufficient_context': 'Мало кадров для оценки',
    'prolonged_activity': 'Движение без отчётливого окончания',
    'weak_vote': 'Мало уверенности в выборе стороны',
    'inconsistent_signals': 'Оценки по мячу и игрокам расходятся',
    'incomplete_response': 'Недостаточно кадров после эпизода',
    'renewed_flight': 'Полёт мяча возобновился',
    'uncertain_flight': 'Траектория недостаточно устойчива',
    'ongoing_motion': 'Игра, возможно, продолжается',
    'outgoing_flight': 'Мяч продолжает движение от игрока',
    'unstable_view': 'Нестабильный ракурс',
    'no_local_settling': 'Движение у мяча не прекратилось',
}


def _payload(doc):
    """Render a scorecard, excluding all source paths, frame data and free text."""
    digest, duration = doc['videoSha256'], doc['duration']
    if not isinstance(digest, str) or not re.fullmatch('[a-f0-9]{64}', digest):
        raise ValueError('expected lowercase video SHA-256')
    if type(duration) not in (int, float) or not math.isfinite(duration) or not 0 < duration <= 21600:
        raise ValueError('invalid video duration')
    points = doc['points']
    rules = {k: doc['rules'][k] for k in ('format', 'setsToWin')}
    card = build(points, rules, doc.get('cuts', ()), change_ends=doc.get('changeEnds', True))
    if card != doc['scorecard']:
        raise ValueError('scorecard does not match votes, rules, end changes, or cuts')
    events = []
    for p in points:
        if p['t'] > duration:
            raise ValueError('event outside video')
        note = REASONS.get(p.get('reason'), 'Исход не определён') if p['side'] is None else ''
        events.append([p['t'], p['side'], note])
    label = {'plai-position-v1':'Положение у сетки','plai-partners-v1':'Движение пар',
             'plai-transfer-v1':'Полёт мяча и движение игроков'}.get(doc.get('method'),'Модель')
    return dict(sha=digest, duration=duration, events=events, card=card, label=label,
                scenario=doc.get('scenarioOnly') is True)


def render(doc, *, comparisons=(), previews=()):
    """Include alternative timelines on the same video clock. Hashes are local only."""
    data = _payload(doc)
    data['alternatives'] = [_payload(row) for row in comparisons]
    if any((other['sha'],other['duration'])!=(data['sha'],data['duration'])
           for other in data['alternatives']):
        raise ValueError('different source video or clock')
    if any(not isinstance(v,str) or not re.fullmatch('[a-f0-9]{64}',v) for v in previews):
        raise ValueError('invalid preview hash')
    data['previews'] = list(previews)
    safe = json.dumps(data,ensure_ascii=True,allow_nan=False,separators=(',', ':'))
    return PAGE.replace('__DATA__', safe.replace('<', r'\u003c').replace('>', r'\u003e').replace('&', r'\u0026'))


PAGE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src blob:; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>SWOOSH · Разбор игры PLAI</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0d191e;color:#eef5f2;font:15px/1.48 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1320px;margin:auto;padding:24px 4vw 36px}header,.bar,.top{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{padding-bottom:18px;border-bottom:1px solid #34464b}strong{letter-spacing:.06em}
b,header strong,.active{color:#c7fa75}h1{font-size:clamp(26px,3vw,38px);line-height:1.1;letter-spacing:-.04em;margin:18px 0 10px}
h2{font-size:19px;margin:0}p{margin:8px 0;color:#becdd0}.warn{color:#ffcd85}small,summary,.meta{color:#b1c1c5;font-size:13px}
.grid{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(315px,1fr);gap:20px;margin:18px 0}
.panel{border-radius:14px;background:#17282f;padding:16px;min-width:0}
.screen{position:relative;background:#0b1419;border-radius:9px;overflow:hidden}canvas{width:100%;aspect-ratio:16/9;display:block}
#cover{position:absolute;top:50%;left:50%;width:88%;text-align:center;transform:translate(-50%,-50%)}
button,.choose{background:#284049;color:#f3f7fb;border:1px solid #435b65;padding:8px 12px;border-radius:8px;cursor:pointer;font:inherit}
.choose,#play:enabled{color:#142616;background:#c7fa75;border-color:#c7fa75;font-weight:650}
button[aria-pressed=true]{background:#c7fa75;color:#142616;font-weight:650}button:disabled{opacity:.5;cursor:default}.choose{display:inline-block;position:relative;overflow:hidden;vertical-align:middle}
.choose input{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%}button:focus-visible,.choose:focus-within,input:focus-visible{outline:3px solid #6bcfde;outline-offset:2px}
input{accent-color:#c7fa75}#seek{width:100%;margin:14px 0 8px}
.bar{justify-content:flex-start;gap:8px}#clock{margin-left:auto;white-space:nowrap}
table{width:100%;border-collapse:collapse;text-align:center}th{font-size:13px;font-weight:500;color:#acbfc7}
th:first-child,td:first-child{text-align:left}td{font-weight:650;font-size:clamp(18px,2vw,26px);border-bottom:1px solid #385059;padding:4px 0}
td:first-child{font-size:16px}td:last-child{color:#c7fa75}#decision{min-height:3em;margin:12px 0 0}
#list{max-height:430px;overflow:auto;scrollbar-color:#59707a #17282f;margin-top:10px}
.item{display:grid;grid-template-columns:30px 64px 1fr auto;gap:6px;width:100%;font-size:14px;text-align:left;border:0;border-radius:0;background:none;border-top:1px solid #344950;padding:11px 6px}
.item:hover,.item[aria-current=true]{background:#2c4750}.item[aria-current=true]{box-shadow:inset 3px 0 #c7fa75}
.badge{font-size:12px;color:#ffcd85;background:#392e20;border-radius:20px;padding:5px 12px}
#message{overflow-wrap:anywhere;margin-top:8px}footer{border-top:1px solid #34464b;padding-top:12px}
code{overflow-wrap:anywhere}button,summary{cursor:pointer}
@media(max-width:850px){.grid{grid-template-columns:1fr}main{padding:15px}#list{max-height:290px}.panel{padding:12px}}
</style></head><body><main>
<header><strong>SWOOSH / PLAI</strong><span class="badge">Оценка · счёт не подтверждён</span></header>
<h1>Разбор игры</h1>
<div class="bar" id="modes"></div><p id="warning" class="warn"></p>
<p id="summary"></p><p id="ends" class="meta"></p>
<div class="grid"><section class="panel">
<div class="screen"><canvas id="picture" width="1280" height="720" aria-label="Видео без звука с закрытым табло"></canvas>
<div id="cover"><h2>Здесь появится видео матча</h2><p>Можно изучить расчёт и без видеозаписи.</p></div></div>
<input type="range" id="seek" min="0" value="0" step="0.001" aria-label="Позиция в записи">
<div class="bar"><button id="prev" aria-label="Предыдущий эпизод">←</button><button id="play" disabled>Пуск</button><button id="next" aria-label="Следующий эпизод">→</button><button id="replay" disabled>Повтор</button><small id="clock"></small></div>
<p id="message" role="status" class="meta">Для воспроизведения выберите исходную запись. Файл остаётся на устройстве.</p>
<label class="choose">Выбрать видео<input id="local" type="file" accept="video/mp4,video/quicktime,.mp4,.mov"></label>
<p class="meta">Звук выключен. Оба верхних угла видео закрыты. Прогноз рассчитан заранее.</p>
</section><section class="panel">
<div class="top"><h2>Условный счёт</h2><small id="stamp"></small></div>
<table><thead><tr><th>Пара</th><th>Сеты</th><th>Геймы</th><th>Очки</th></tr></thead>
<tbody><tr><td>А</td><td id="s0"></td><td id="g0"></td><td id="p0"></td></tr>
<tr><td>Б</td><td id="s1"></td><td id="g1"></td><td id="p1"></td></tr></tbody></table>
<p id="decision" aria-live="polite"></p><p class="meta" id="history"></p>
<div class="top"><h2>Эпизоды</h2><label class="meta"><input id="unclear" type="checkbox"> Без прогноза стороны</label></div>
<div id="list" aria-label="Перейти к концу эпизода"></div>
</section></div>
<footer><h2>Что удалось восстановить</h2><p id="total"></p><p id="alternatives"></p>
<p id="format"></p>
<p>Расчёт предполагает старт с нуля, одно очко на каждый эпизод и отсутствие пропусков. Пара А начинает у камеры. После склейки рассматриваются обе расстановки. Прочерк означает, что единого значения нет. Даже совпадение всех вариантов не подтверждает исход матча.</p>
<details><summary>Допустимые файлы по SHA-256</summary><code id="digest"></code></details>
</footer></main>
<script id="data" type="application/json">__DATA__</script>
<script>
'use strict';
const el=id=>document.getElementById(id), put=(id,v)=>{el(id).textContent=v};
const primary=JSON.parse(el('data').textContent), modes=[primary,...primary.alternatives];
let data=primary, card=data.card, events=data.events, rows=card.timeline;
const two=n=>String(n).padStart(2,'0'), clock=t=>two(Math.floor(t/60))+':'+two(Math.floor(t%60));
const pair=x=>x?x.join('–'):'—';
const label=side=>side==='near'?'Ближняя':side==='far'?'Дальняя':'Неясно';
const video=document.createElement('video'), ctx=el('picture').getContext('2d',{alpha:false});
function silence(){video.defaultMuted=true;video.muted=true;video.volume=0}
silence();video.onvolumechange=()=>{if(!video.muted||video.volume) silence()};
video.playsInline=true;video.disablePictureInPicture=true;video.disableRemotePlayback=true;
video.controls=false;
let ready=false, url=null, serial=0, selected=-2, position=0, stop=null, frame=0;
const buttons=[];
function describe(){
put('warning',data.scenario?'Эксперимент. Даже слабые признаки могут дать очко одной из пар.':'');
if(card.blockedBy?.reason==='after_match_end'){
    const n=card.timeline.length;
    put('warning','Модель завершила матч в '+clock(rows[n-1].t)+' после '+n+
        ' начислений. Ещё '+(events.length-n)+' эпизодов противоречат этому результату.');
}
put('summary',clock(data.duration)+' · Эпизодов по оценке модели — '+events.length+
    '. Сторона определена в '+(events.length-card.abstentions)+' из них.');
put('digest',[data.sha,...primary.previews].join(' · '));
put('ends',card.assumptions.changeEnds
    ?'Допущение расчёта — пары меняются сторонами после нечётных геймов, каждых шести очков тай-брейка и при его завершении.'
    :'Допущение расчёта — пары остаются на своих сторонах корта, включая тай-брейки. Очерёдность подачи сохраняется.');
put('format',(card.rules.format==='golden'?'Решающее очко при 40–40':'Игра с преимуществом')+
    ' · Для победы нужно выиграть сетов — '+card.rules.setsToWin+'. Склеек — '+card.cuts+'.');
const end=card.end;
put('total','Однозначная последовательность с начала записи — '+card.uniquePrefix+' из '+events.length+
    '.'+(card.firstAmbiguous?' Первое расхождение в '+clock(card.firstAmbiguous.t)+'.':'')+
    (end?' Вариантов счёта в конце — '+end.distinctScores+'. '+
    (end.finished===false?'Матч по расчёту не завершён.':end.finished===true?'Во всех вариантах матч завершён.':'Неясно, завершился ли матч.'):
    ' Расчёт остановлен. '+(card.blockedBy.reason==='after_match_end'?'После возможного конца матча обнаружен ещё один эпизод.':'Слишком много вариантов.')));
put('alternatives',end&&events.length?'Примеры в конце записи (сеты / геймы / очки) — '+
    end.examples.map(x=>[x.sets,x.games,x.points].map(pair).join(' / ')).join('  ·  ')+'.':'');
}
if(primary.previews.length)put('message','Выберите приложенный MP4 или оригинал матча. Файл остаётся на устройстве.');
el('seek').max=data.duration;
const zero={sets:[0,0],games:[0,0],points:['0','0'],setScores:[],agreed:true};
function update(t){
    position=t;el('seek').value=t;put('clock',clock(t)+' / '+clock(data.duration));
    let lo=0,hi=events.length;
    while(lo<hi){const mid=(lo+hi)>>1;if(events[mid][0]<=t+.00001)lo=mid+1;else hi=mid}
    const i=lo-1;
    if(i===selected)return;
    if(buttons[selected])buttons[selected].removeAttribute('aria-current');
    selected=i;
    if(buttons[i]){
        const b=buttons[i],list=el('list');b.setAttribute('aria-current','true');
        if(!b.hidden){
            const r=b.getBoundingClientRect(), box=list.getBoundingClientRect();
            if(r.top<box.top||r.bottom>box.bottom)list.scrollTop+=(r.top-box.top)-list.clientHeight/3;
        }
    }
    el('prev').disabled=i<0;el('next').disabled=i+1>=events.length;
    el('replay').disabled=!ready||i<0;
    const row=i<0?zero:rows[i];
    put('stamp',i<0?'Старт':'После № '+(i+1));
    for(let j=0;j<2;j++){
        put('s'+j,row?.sets?.[j]??'—');put('g'+j,row?.games?.[j]??'—');put('p'+j,row?.points?.[j]??'—');
    }
    let msg=i<0?'Начальный счёт принят условно.':events[i][2]||label(events[i][1])+' пара, по оценке модели';
    if(!row)msg+=' · расчёт остановлен';
    else if(i>=0){
        if(row.winnerTeam!=null)msg+=' · '+['А','Б'][row.winnerTeam];
        if(!row.agreed)msg+=' · вариантов счёта — '+row.distinctScores;
        if(row.cut)msg+=' · склейка';
    }
    put('decision',msg);el('decision').className=(!row?.agreed||events[i]?.[1]===null)?'warn':'active';
    put('history',row?.setScores?.length?'Сыгранные сеты · '+row.setScores.map(pair).join(', '):'');
}
function listRows(){
    let count=0;
    for(let i=0;i<buttons.length;i++){
        buttons[i].hidden=el('unclear').checked&&events[i][1]!==null;
        buttons[i].style.display=buttons[i].hidden?'none':'';
        if(!buttons[i].hidden)count++;
    }
    el('empty').hidden=!!count;
}
function rebuild(){
describe();
events.forEach(([t,side],i)=>{
    const b=document.createElement('button');b.className='item';
    for(const text of [i+1,clock(t),label(side),pair(rows[i]?.points)]){
        const cell=document.createElement('span');cell.textContent=text;b.append(cell);
    }
    if(side===null)b.classList.add('warn');
    b.onclick=()=>seek(t);buttons.push(b);el('list').append(b);
});
const empty=document.createElement('p');empty.id='empty';empty.textContent='Нет подходящих эпизодов.';
el('list').append(empty);listRows();el('unclear').onchange=listRows;
}
const tabs=modes.length<2?[]:modes.map((mode,i)=>{
    const b=document.createElement('button');
    b.textContent=mode.label;
    b.setAttribute('aria-pressed',String(i===0));
    b.onclick=()=>{
        if(mode===data)return;
        pause();stop=null;
        data=mode;card=data.card;events=data.events;rows=card.timeline;
        tabs.forEach(item=>item.setAttribute('aria-pressed',String(item===b)));
        buttons.length=0;selected=-2;el('unclear').checked=false;el('list').replaceChildren();
        rebuild();update(position);
    };
    el('modes').append(b);return b;
});
rebuild();
function blank(){ctx.fillStyle='#0b1419';ctx.fillRect(0,0,1280,720)}
function paint(){
    if(!ready||video.readyState<2||video.seeking)return;
    const w=video.videoWidth,h=video.videoHeight;
    // Sample three safe rectangles only. Extra guard pixels keep edge interpolation
    // outside the private region. The decoder is never inserted into the DOM.
    const x=Math.ceil(w*.35)+4,y=Math.ceil(h*.28)+4;
    const right=Math.floor(w*.65)-4, top=Math.ceil(h*.15)+4;
    if(right<=x||y<=top||h<=y)return;
    blank();ctx.imageSmoothingEnabled=false;
    ctx.drawImage(video,x,0,right-x,top,1280*x/w,0,1280*(right-x)/w,720*top/h);
    ctx.drawImage(video,x,top,w-x,y-top,1280*x/w,720*top/h,1280*(w-x)/w,720*(y-top)/h);
    ctx.drawImage(video,0,y,w,h-y,0,720*y/h,1280,720*(h-y)/h);
}
function pause(){video.pause();cancelAnimationFrame(frame);put('play','Пуск')}
function seek(t){
    pause();stop=null;t=Math.min(data.duration,Math.max(0,t));update(t);
    if(ready){blank();video.currentTime=t}
}
function tick(){
    if(!ready||video.paused)return;
    if(stop!==null&&video.currentTime>=stop){seek(stop);return}
    paint();update(video.currentTime);frame=requestAnimationFrame(tick);
}
async function play(){
    if(!ready)return;
    silence();const generation=serial;
    try{
        await video.play();
        if(generation===serial&&!video.paused){put('play','Пауза');cancelAnimationFrame(frame);tick()}
    }catch{if(generation===serial)put('message','Браузер не смог начать воспроизведение.')}
}
el('prev').onclick=()=>seek(selected>0?events[selected-1][0]:0);
el('next').onclick=()=>{if(events[selected+1])seek(events[selected+1][0])};
el('seek').oninput=e=>seek(+e.target.value);
el('play').onclick=()=>{stop=null;if(video.paused){if(video.ended)seek(0);play()}else pause()};
el('replay').onclick=()=>{
    if(selected<0||!ready)return;
    const t=events[selected][0];seek(t-5);stop=Math.min(t+.7,data.duration);play();
};
video.onseeked=paint;video.onloadeddata=paint;
video.onended=()=>{pause();paint();update(data.duration)};
function clear(){
    ready=false;pause();stop=null;blank();el('cover').hidden=false;
    el('play').disabled=true;el('replay').disabled=true;
    video.removeAttribute('src');video.load();
    if(url)URL.revokeObjectURL(url);url=null;
}
video.onerror=()=>{if(url){clear();put('message','Видео не декодируется в этом браузере.')}};
video.onloadedmetadata=()=>{
    if(!url||video.currentSrc!==url)return;
    if(!Number.isFinite(video.duration)||Math.abs(video.duration-data.duration)>.5||
       !video.videoHeight||Math.abs(video.videoWidth/video.videoHeight-16/9)>.02){
        clear();put('message','Длительность или формат видео не совпадает с расчётом.');return;
    }
    ready=true;el('cover').hidden=true;el('play').disabled=false;el('replay').disabled=selected<0;
    video.currentTime=position;put('message','Файл подтверждён по SHA-256. Видео воспроизводится локально.');
};
el('local').onchange=async e=>{
    const file=e.target.files[0];if(!file)return;
    e.target.value='';const generation=++serial;clear();
    put('message','Проверяем SHA-256 файла на устройстве…');
    try{
        if(!globalThis.crypto?.subtle)throw Error();
        const hash=await crypto.subtle.digest('SHA-256',await file.arrayBuffer());
        if(generation!==serial)return;
        const hex=Array.from(new Uint8Array(hash),v=>v.toString(16).padStart(2,'0')).join('');
        if(hex!==data.sha&&!primary.previews.includes(hex)){put('message','Файл не совпадает с записью этого матча.');return}
        url=URL.createObjectURL(file);silence();video.src=url;
    }catch{
        if(generation===serial)put('message','Не удалось проверить файл. Откройте HTML в актуальном браузере на компьютере со свободной памятью.');
    }
};
window.addEventListener('pagehide',()=>{serial++;clear()});
blank();update(0);
</script></body></html>"""
