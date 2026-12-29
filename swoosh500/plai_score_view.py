"""Generate a self-contained provisional replay. Optional embedded silent mosaic, no network."""

import json
import math
from base64 import b64encode

from .observed_ends import near_at
from .plai_display import Display

# Local descriptions only. Do not forward arbitrary input text to the replay.
PHASE_NOTES = {
    ("point", "unanswered_high_lob"): "Высокая свеча пропала из поля зрения. Следующего удара не видно.",
    ("point", "deep_wide_exit"): "Мяч ушёл в сторону в глубине корта. Ответа не видно.",
    ("point", "retreating_lift"): "Мяч поднялся в глубине корта. Следующий короткий след остался на той же стороне.",
    ("point", "deep_exit_before_handling"): "После высокого бокового пролёта виден разрозненный след в глубине. Касание стекла не подтверждено.",
    ("point", "deep_collection"): "После пролёта в глубине корта виден возможный подбор мяча.",

    ("point", "low_retrieval_turn"): "Мяч резко изменил направление у пола. Ответа через сетку не видно.",
    ("point", "post_recoil"): "После высокой дуги мяч вернулся к стойке на малой высоте.",
    ("point", "wide_pass"): "После низкого пролёта у края корта мяч удалялся от стойки. Ответа не видно.",
    ("point", "interrupted_lift"): "Мяч резко поднялся у сетки. Продолжение полёта потеряно.",
    ("point", "steep_interruption"): "Короткое резкое снижение после высокой дуги. Место отскока не подтверждено.",
    (
        "point",
        "interrupted_wide_cross",
    ): "После перелёта у стойки мяч отклонился внутрь корта. Возможно касание ограждения до пола.",
    (
        "point",
        "late_corner_rebound",
    ): "Мяч снова виден низко в углу. По времени полёта вероятен пропущенный отскок.",
    (
        "point",
        "unanswered_low_drop",
    ): "В том же секторе мяч повторно опустился ниже камер. Ответа нет.",
    (
        "point",
        "unanswered_rebound",
    ): "Две камеры видят подъём после низкого пролёта. Ответа нет.",
    (
        "point",
        "unanswered_descent",
    ): "После низкого удара мяч снизился на другой половине. Ответа нет.",
    (
        "point",
        "unanswered_drive",
    ): "Две камеры видят снижение быстрого мяча в глубине корта.",
    (
        "point",
        "unanswered_skid",
    ): "Мяч прошёл низко у боковой стены. Продолжение не видно.",
    ("point", "unanswered_lift"): "Высокий мяч шёл к сетке. Перелёт не подтверждён.",
    (
        "point",
        "projected_side_before_floor",
    ): "По траектории мяч достиг боковой стены до первого отскока.",
    (
        "point",
        "projected_glass_before_floor",
    ): "По траектории мяч достиг заднего стекла до первого отскока.",
    (
        "point",
        "low_rebound_drop",
    ): "После низкого отскока мяч снова снижается в том же секторе. Ответа не видно.",
    (
        "point",
        "low_post_reversal",
    ): "У стойки мяч развернулся ниже камер и остался на той же стороне.",
    (
        "point",
        "post_crest",
    ): "У края обзора мяч резко снизился до высоты сетки. Ответа не видно.",
    (
        "point",
        "stereo_long_lob",
    ): "По траектории свеча достигает заднего стекла до отскока.",
    ("point", "stereo_low_net"): "Оценка по двум камерам указывает на удар ниже ленты.",
    ("point", "stereo_low_sweep"): "Низкий мяч уходит в сторону. Перелёта не видно.",
    (
        "point",
        "detached_reversal",
    ): "После ухода у стойки низкий след движется обратно. Возможно, это другой мяч.",
    (
        "point",
        "detached_crossing",
    ): "Слишком резкая смена направления и глубины. Последний след под вопросом.",
    (
        "point",
        "deep_drive_partners",
    ): "После снижения мяча в глубине корта соперники принимающей пары сблизились.",
    (
        "point",
        "regroup_after_attack",
    ): "После атаки мяч исчез на другой половине, а партнёры атакующей пары сблизились.",
    (
        "point",
        "low_edge_exit",
    ): "Последний низкий след уходит к краю обзора. Возврат не виден.",
    (
        "point",
        "occluded_corner_descent",
    ): "После паузы мяч снова виден ниже в том же углу. Возможен аут.",
    (
        "point",
        "interrupted_high_return",
    ): "После свечи видно короткое снижение. Ответ не подтверждён.",
    ("point", "stranded_wide_sweep"): "Мяч сместился к стойке. Возврата не видно.",
    (
        "point",
        "unanswered_deep_drive",
    ): "Быстрый перелёт в глубину корта без видимого ответа.",
    (
        "point",
        "short_overhead_after_reception",
    ): "После низкого приёма мяч резко снизился. Возврат не виден.",
    (
        "point",
        "descending_lob_after_gap",
    ): "Свеча пропала на подъёме и вернулась на снижении. Возможен аут.",
    (
        "point",
        "two_deep_drops",
    ): "Два снижения в глубине корта. Возврат через сетку не виден.",
    ("point", "projected_net_stop"): "По траектории мяч не проходит над сеткой.",
    ("point", "projected_own_floor"): "Расчётное падение на своей половине до сетки.",
    (
        "point",
        "unsupported_post_drop",
    ): "После потери у стойки виден низкий спад без ответа.",
    ("point", "detached_low_arc"): "После паузы у стойки видна отдельная низкая дуга.",
    (
        "point",
        "deep_drop_past_fixed_ray",
    ): "Мяч опустился в глубине корта. Другая отметка почти неподвижна.",
    (
        "point",
        "high_rebound_then_roll",
    ): "Высокий возврат из глубины. Возможно касание стекла до пола.",
    ("preparation", "one_side_handling"): "Похоже на передачу мяча. Счёт сохранён.",
    ("preparation", "no_supported_return"): "Мяч потерян из виду. Исход не определён.",
    ("rally", "rally_continues"): "Виден ответный удар. Игра продолжается.",
    ("rally", "observed_transfer"): "Мяч перешёл на другую сторону.",
    ("settling", "await_reply"): "Ждём продолжения полёта.",
    (
        "point",
        "stalled_near_net",
    ): "После снижения у сетки мяч почти остановился. Ответа не видно.",
    (
        "point",
        "own_half_lift",
    ): "Высокий удар предположительно закончился на своей половине.",
    (
        "point",
        "wide_fade",
    ): "Мяч ушёл к стойке и пропал. Возможное окончание по направлению полёта.",
    (
        "point",
        "projected_side_rebound",
    ): "По полёту у стойки мяч мог коснуться боковой стены до пола.",
    ("point", "deep_lob_exit"): "Свеча ушла глубоко. Возможен аут.",
    ("point", "steep_net_drop"): "Мяч резко опустился у сетки. Ответ не виден.",
    ("point", "return_below_tape"): "Низкий возврат к сетке. Перелёт не виден.",
    (
        "point",
        "low_stranded_after_exchange",
    ): "После обмена мяч остался низко на одной стороне.",
    ("point", "wide_cross_then_quiet"): "После перелёта у стойки ответ не виден.",
    ("point", "unplayed_high_exit"): "Мяч пропал на высоте. Возможен аут.",
}


def _clock(t):
    if type(t) not in (float, int) or not (0 <= t <= 2**53 and math.isfinite(t)):
        raise ValueError("Invalid replay clock")
    return t


def render(
    events,
    phases,
    scores,
    start,
    end,
    change_ends,
    *,
    swaps=None,
    provisional_end=False,
) -> str:
    """Bind one Display snapshot to each decision at its publication time."""
    if _clock(start) > _clock(end) or len(events) != len(scores):
        raise ValueError("Invalid replay bounds or score count")
    display = Display(
        golden=True, change_ends=change_ends, provisional_end=provisional_end
    )
    data = {
        "start": start,
        "end": end,
        "change": change_ends,
        "swaps": swaps,
        "initial": display.snapshot(),
        "calls": [],
        "phases": [],
        "notes": [],
        "gaps": [],
    }
    for event, score in zip(events, scores):
        at = _clock(event["availableAt"])
        if _clock(event["t"]) > at:
            raise ValueError("Decision precedes observation")
        state = display.push(
            at, event["side"], observed_near=near_at(swaps, event["t"])
        )
        if any(score.get(k) != v for k, v in state.items()):
            raise ValueError("Score does not correspond to publication")
        if at <= end:
            data["calls"].append({"at": at, "contact": event["t"], "score": state})
    previous = -1
    for row in phases:
        at = _clock(row["at"])
        if at < previous or row["phase"] not in (
            "preparation",
            "rally",
            "settling",
            "point",
        ):
            raise ValueError("Invalid phase timeline")
        previous = at
        if at <= end:
            data["phases"].append([at, row["phase"]])
            key = row["phase"], row.get("reason")
            data["notes"].append(PHASE_NOTES.get(key, ""))
            if key == ("preparation", "no_supported_return"):
                data["gaps"].append(at)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    return _PAGE.replace("__DATA__", payload)


def embed(page, mp4):
    """Attach a local silent quartet preview after all calls have been made."""
    panel = (
        '<div class="panel feed"><video id="court" playsinline muted preload="auto" '
        'aria-label="Четыре камеры с отметками мяча" src="data:video/mp4;base64,'
        + b64encode(mp4).decode("ascii")
        + '"></video>'
        '<p id="legend">C1 и C2 · ближняя сторона &nbsp; ／ &nbsp; C3 и C4 · дальняя сторона'
        "<br>Кружок показывает, где камера обнаружила мяч.</p></div>"
    )
    return (
        page.replace("default-src 'none';", "default-src 'none'; media-src data:;")
        .replace(
            '<div class="grid"><section>', '<div class="grid"><section>' + panel, 1
        )
        .replace('<option value="1">', '<option selected value="1">')
        .replace('<option selected value="4">', '<option value="4">')
        .replace('<option value="16">16×</option><option value="32">32×</option>', "")
    )


_PAGE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Свуш · Повтор счёта</title>
<style>
:root{color-scheme:dark;--bg:#091215;--panel:#111f24;--line:#2a3b40;--muted:#aec0c4;--a:#cdff66;--b:#74dfff;--amber:#ffc572}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(ellipse at 18% 0,#153036,transparent 55%),var(--bg);
min-height:100vh;color:#f5faf8;font:16px/1.4 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1176px;margin:auto;padding:clamp(14px,4vw,50px)}
header,.row,.controls,.name,.brand{display:flex;align-items:center;gap:14px}
header,.row,.controls{justify-content:space-between}
header{margin-bottom:30px}
.brand{font-size:26px;font-weight:950;font-style:italic;letter-spacing:-1.4px}
.brand svg{color:var(--a)}
small,.muted,.info{color:var(--muted);font-size:13px}
.tag{border-radius:99px;padding:6px 12px;color:var(--amber);background:#372e23;font-size:13px;font-weight:600}
.grid{display:grid;grid-template-columns:minmax(0,2fr) minmax(280px,1fr);gap:18px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:22px;min-width:0;overflow:hidden}
.board{padding:clamp(14px,2.4vw,30px)}
h1,h2,p{margin:0}
h1{font-size:22px;letter-spacing:-.6px}
h2{font-size:17px}
#phase{font-size:14px;color:var(--a);font-weight:600}
#phase:before{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:8px;background:currentColor}
#phase[data-phase=settling]{color:var(--amber)}
#phase[data-phase=preparation],#phase[data-phase=idle]{color:var(--muted)}
.team{display:grid;grid-template-columns:minmax(0,1fr) 14% 15% 24%;align-items:center;text-align:center}
.labels{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin:30px 0 8px}
.labels span:first-child{text-align:left}
.team.line{padding:12px 0;border-top:1px solid var(--line);font-weight:650;font-size:clamp(26px,3vw,38px)}
.a{--ink:var(--a)}.b{--ink:var(--b)}
.name{text-align:left;font-size:clamp(16px,2.2vw,23px);gap:12px}
.name:before{content:"";width:5px;height:46px;border-radius:8px;background:var(--ink)}
.name small{display:block;font-weight:450;margin-top:3px}
.points{border-radius:14px;color:var(--ink);background:#0b171a;
font:bold clamp(44px,6vw,78px)/1.32 system-ui;letter-spacing:-.05em}
.won .points{background:var(--ink);color:#0a1a1c}
#last{border-top:1px solid var(--line);padding-top:18px;min-height:70px}
#last b{color:var(--ink,#eef6f6);font-size:16px}
#detail,#sets,#notice{margin-top:5px}
#notice{color:var(--amber);font-size:14px}
#hint{margin-top:8px;min-height:20px}
#gaps{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-top:12px}
#gaps:empty{display:none}
#gaps button{padding:6px 12px;color:var(--amber);background:#372e23;font-size:13px}
.transport{margin-top:18px;padding:20px 26px}
#time{font-size:20px;font-weight:650}
.scrub{position:relative;margin:6px 0 10px;height:32px}
input{margin:0;position:relative;width:100%;height:32px;accent-color:var(--a);cursor:pointer}
#ticks{position:absolute;inset:0 8px;pointer-events:none}
#ticks i{background:var(--muted);width:2px;height:5px;position:absolute;top:0}
button,select{font:inherit;color:inherit;border:0;cursor:pointer;background:#203238;border-radius:12px;min-height:44px}
button:hover,select:hover{filter:brightness(1.22)}
button:disabled{opacity:.4;cursor:default}
:focus-visible{outline:3px solid white;outline-offset:1px}
select{padding:0 8px}
.tools{display:flex;gap:8px}
.tools button{display:grid;place-items:center;width:46px}
#play{width:58px;color:var(--bg);background:var(--a)}
button svg{width:20px;height:20px;fill:currentColor}
.journal{display:flex;flex-direction:column}
.journal>.row{padding:22px 20px 16px}
#list{overflow:auto;height:0;flex:1;scrollbar-width:thin;scrollbar-color:#426269 transparent;padding:0 12px 14px}
#list button{display:grid;width:100%;grid-template-columns:26px 1fr auto;align-items:center;text-align:left;gap:8px;
padding:13px 10px;background:none;border-radius:10px;color:var(--muted);font-size:14px}
#list button:hover{background:#1c3035}
#list button[aria-current=true]{background:#283e43;color:white}
#list b{color:var(--ink,inherit);font-weight:600}
#list small{font-size:12px}
#list p{padding:20px 10px}
footer{margin-top:18px;color:var(--muted);line-height:1.7;font-size:13px}
@media(max-width:860px){
.grid{grid-template-columns:1fr}.journal #list{height:auto;max-height:325px;flex:auto}
.name{font-size:20px}.points{font-size:60px}header{margin-bottom:20px}}
@media(max-width:540px){
.brand{font-size:21px;gap:7px}.tag{font-size:11px;padding:6px 8px}.brand svg{width:30px}
header .muted{display:none}.panel{border-radius:16px}
.team{grid-template-columns:minmax(0,1fr) 14% 15% 22%}.name{font-size:16px;gap:7px}
.name small{font-size:11px}.points{font-size:clamp(34px,10vw,48px);border-radius:10px}
.team.line{font-size:23px}.labels{font-size:10px;letter-spacing:0;margin-top:22px}
h1{font-size:18px}#phase{font-size:12px}.transport{padding:14px}
.controls,.row{gap:6px}.grid{gap:12px}.transport{margin-top:12px}
.tools{gap:5px}.tools button{width:39px}#play{width:47px}#last b{font-size:14px}}
.feed{position:relative;margin-bottom:12px}
.feed video{width:100%;display:block;background:#091215;aspect-ratio:8/5}
.feed p{text-align:center;padding:6px;color:var(--muted);font-size:12px}
.feed+.board{padding:14px 20px}
.feed+.board .team.line{padding:5px 0;font-size:26px}
.feed+.board .points{font-size:36px}
.feed+.board .labels{margin:8px 0 4px}
.feed+.board #last{padding-top:8px;min-height:48px}
.feed~.transport{padding:12px 20px;margin-top:12px}
@media(min-width:861px){
.grid:has(.feed){grid-template-columns:minmax(0,1.1fr) minmax(0,1fr)}
section:has(.feed){display:contents}
.feed{grid-column:1;grid-row:1;align-self:center;margin:0}
.feed+.board{grid-column:2;grid-row:1;display:flex;flex-direction:column;justify-content:center}
.feed+.board .team.line{padding:12px 0}
.feed+.board .points{font-size:52px}
.feed~.transport{grid-column:1;grid-row:2;align-self:start;margin:0}
.grid:has(.feed) .journal{grid-column:2;grid-row:2;height:250px}
}
</style></head>
<body><main>
<header><div class="brand"><svg aria-hidden="true" width="42" height="35" viewBox="0 0 42 35" fill="none">
<path d="M2 24Q17 11 31 14M8 31Q19 21 31 21M4 13Q14 6 22 6" stroke="currentColor" stroke-width="4"/>
<circle cx="34" cy="7" r="6" fill="currentColor"/></svg>СВУШ</div>
<span class="muted">Повтор · 4 виртуальные камеры</span><span class="tag">Предварительный счёт</span></header>
<div class="grid"><section>
<div class="panel board">
<div class="row"><h1>Счёт на корте</h1><span id="phase"></span></div>
<div class="team labels"><span>Пара</span><span>Сеты</span><span>Геймы</span><span>Очки</span></div>
<div class="team line a" id="a"><div class="name"><div>Пара A<small></small></div></div><span></span><span></span><span class="points"></span></div>
<div class="team line b" id="b"><div class="name"><div>Пара B<small></small></div></div><span></span><span></span><span class="points"></span></div>
<div id="last" aria-live="polite"><b id="winner"></b><p class="info" id="detail"></p></div>
<p class="info" id="hint"></p><p class="info" id="sets"></p><p id="notice" role="status"></p>
</div>
<div class="panel transport"><div class="row"><div><span id="time"></span> <small id="end"></small></div>
<small id="count"></small></div>
<div class="scrub"><div id="ticks"></div><input id="seek" aria-label="Время повтора" type="range" step="any"></div>
<div class="controls">
<div class="tools">
<button id="prev" aria-label="Предыдущее решение"><svg viewBox="0 0 20 20"><path d="M3 3h2v14H3zM17 3L6 10l11 7z"/></svg></button>
<button id="play" aria-label="Воспроизвести"><svg viewBox="0 0 20 20"><path id="icon"/></svg></button>
<button id="next" aria-label="Следующее решение"><svg viewBox="0 0 20 20"><path d="M15 3h2v14h-2zM3 3l11 7L3 17z"/></svg></button></div>
<select id="speed" aria-label="Скорость повтора"><option value=".5">0,5×</option>
<option value="1">1×</option><option value="2">2×</option><option selected value="4">4×</option>
<option value="8">8×</option><option value="16">16×</option><option value="32">32×</option></select>
</div><div id="gaps" aria-live="polite"></div></div>
</section>
<aside class="panel journal"><div class="row"><h2>Журнал решений</h2><small id="progress"></small></div>
<div id="list"></div></aside></div>
<footer>Свуш считает с нуля. Начальный счёт и решения не подтверждены. <span id="rules"></span><br>
Повтор по четырём виртуальным камерам. В журнале указано время, когда решение стало доступно.</footer>
<noscript>Для просмотра повтора включите JavaScript.</noscript></main>
<script type="application/json" id="data">__DATA__</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const {start,end,change,swaps,initial,calls,phases,notes,gaps}=JSON.parse($('data').textContent);
const pad=n=>String(n).padStart(2,'0');
function clock(t){
 const n=Math.floor(t*10+1e-8);
 return pad(Math.floor(n/600))+':'+pad(Math.floor(n/10)%60)+','+n%10;
}
const names=['Пара A','Пара B'], sides={near:'Ближняя',far:'Дальняя'};
const states={idle:'Начало повтора',preparation:'Подготовка',rally:'Розыгрыш',settling:'Ожидание ответа',point:'Решение'};
const warnings={paused:'Победитель не определён. Счёт приостановлен.',
 finish_pending:'Возможный матчбол. Итог не подтверждён, наблюдение продолжается.',
 finish_disputed:'Игра продолжилась. Итог оспорен, следующие решения сохранены без начисления.',
 finished:'По расчёту матч завершён.',contradiction:'После расчётного конца матча есть ещё решения. Счёт остановлен.'};
const seek=$('seek'), list=$('list');
seek.min=start;seek.max=end;seek.disabled=start===end;$('play').disabled=start===end;
$('rules').textContent='Золотое очко. '+(swaps?'Смена по движению игроков у обеих стоек.':change?'Смена сторон по правилам.':'Стороны закреплены.');
$('end').textContent='/ '+clock(end);
let lastSwap=-2, now=start, gapIndex=-1, index=-2, playing=false, stamp=0, frame=0;
const links=calls.map(({at},i)=>{
 const b=document.createElement('button');
 const n=document.createElement('small'), label=document.createElement('b'), time=document.createElement('span');
 n.textContent=pad(i+1);time.textContent=clock(at);
 b.append(n,label,time);b.onclick=()=>jump(at);list.append(b);
 if(end>start && at>=start){
  const tick=document.createElement('i');
  tick.style.left=(at-start)/(end-start)*100+'%';$('ticks').append(tick);
 }
 return b;
});
if(!calls.length){const p=document.createElement('p');p.className='muted';p.textContent='В этом отрезке нет решений.';list.append(p)}
function lastBefore(values,timeOf){
 let lo=0,hi=values.length;
 while(lo<hi){const mid=(lo+hi)>>1;if(timeOf(values[mid])<=now)lo=mid+1;else hi=mid}
 return lo-1;
}
function update(){
 $('time').textContent=clock(now);seek.value=now;seek.setAttribute('aria-valuetext',clock(now));
 const phaseIndex=lastBefore(phases,p=>p[0]);
 const phase=phases[phaseIndex]?.[1]||'idle';
 $('hint').textContent=notes[phaseIndex]||'';
 // Recompute even if the winner did not change. Never show future gaps.
 const gi=lastBefore(gaps,t=>t);
 if(gi!==gapIndex){
  gapIndex=gi;
  const box=$('gaps');
  box.replaceChildren();
  if(gi>=0){
   const label=document.createElement('small');
   label.textContent='Потери мяча без решения · '+(gi+1);
   const button=document.createElement('button');
   button.textContent='Пересмотреть · '+clock(gaps[gi]);
   button.onclick=()=>{jump(gaps[gi]-7);toggle(true)};
   box.append(label,button);
  }
 }
 $('phase').textContent=states[phase];$('phase').dataset.phase=phase;
 const i=lastBefore(calls,e=>e.at);
 $('prev').disabled=now<=start;$('next').disabled=i+1>=calls.length;
 const swapIndex=swaps?lastBefore(swaps,v=>v):-1;
 if(index===i&&swapIndex===lastSwap)return;
 lastSwap=swapIndex;
 index=i;
 const s=calls[i]?.score||initial;
 const court=swaps&&s.status==='live'?(swapIndex+1)%2:s.nearTeam;
 $('progress').textContent=(i+1)+' / '+calls.length;
 $('count').textContent='Очков учтено · '+s.pointCount;
 $('notice').textContent=warnings[s.status]||'';
 $('sets').textContent=s.setScores.length?'Сеты по порядку · '+s.setScores.map(x=>x.join('–')).join('   '):'';
 for(const [j,line] of [$('a'),$('b')].entries()){
  line.classList.toggle('won',s.team===j);
  line.querySelector('small').textContent=court===null?'Сторона не указана':court===j?'Ближняя сторона':'Дальняя сторона';
  [s.sets,s.games,s.points].forEach((col,k)=>line.children[k+1].textContent=col[j]);
 }
 let last=i;
 while(last>=0&&!calls[last].score.awarded)last--;
 const e=calls[last];
 $('last').className=e?(e.score.team?'b':'a'):'';
 $('winner').textContent=e?'Последнее очко · '+names[e.score.team]+' · '+sides[e.score.side]+' сторона':'Пока нет зачтённых очков';
 $('detail').textContent=e?'Конец розыгрыша ≈ '+clock(e.contact)+'   ·   Решение в '+clock(e.at):'Стартовый счёт принят за 0–0.';
 links.forEach((b,j)=>{
  const team=j<=i?calls[j].score.team:null;
  b.children[1].textContent=j>i?'Скрыто':team===null?'Не зачтено':names[team];
  b.className=team===null?'':team?'b':'a';
  b.setAttribute('aria-current',String(i===j));
 });
 if(i<0)list.scrollTop=0;
 else {
  const b=links[i], y=b.getBoundingClientRect().top-list.getBoundingClientRect().top;
  if(y<0||y+b.offsetHeight>list.clientHeight)list.scrollTop+=y-(list.clientHeight-b.offsetHeight)/2;
 }
}
let media=$('court');
function noVideo(){
 if(!media)return;
 media.pause();media=null;
 $('legend').textContent='Видео недоступно. Можно продолжить повтор по журналу.';
 stamp=performance.now();
}
if(media){
 media.onerror=noVideo;
 media.onended=()=>{if(media&&playing)jump(end)};
 $('speed').onchange=()=>{if(media)media.playbackRate=Number($('speed').value)};
 if(media.error)noVideo();
}
function toggle(on){
 playing=on;cancelAnimationFrame(frame);
 $('play').setAttribute('aria-label',on?'Пауза':now>=end?'Сначала':'Воспроизвести');
 $('icon').setAttribute('d',on?'M4 3h4v14H4zM12 3h4v14h-4z':'M4 2l13 8-13 8z');
 if(media){
  if(on){media.playbackRate=Number($('speed').value);media.play().catch(err=>{if(err.name!=='AbortError')noVideo()})}
  else media.pause();
 }
 if(on){stamp=performance.now();frame=requestAnimationFrame(tick)}
}
function tick(t){
 now=media?Math.min(end,start+media.currentTime):Math.min(end,now+Math.max(0,t-stamp)/1000*Number($('speed').value));stamp=t;
 update();if(now>=end)toggle(false);else frame=requestAnimationFrame(tick);
}
function jump(t){now=Math.max(start,Math.min(end,t));toggle(false);if(media)media.currentTime=now-start;update()}
$('prev').onclick=()=>jump(calls[now===calls[index]?.at?index-1:index]?.at??start);
$('next').onclick=()=>jump(calls[index+1]?.at??end);
$('play').onclick=()=>{if(now>=end)jump(start);toggle(!playing)};
seek.oninput=()=>jump(Number(seek.value));
document.addEventListener('visibilitychange',()=>{if(document.hidden)toggle(false)});
jump(start);
</script></body></html>"""
