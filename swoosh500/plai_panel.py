"""Build an offline Russian trial scoreboard from plai_live JSONL publications."""
import argparse
import json
import math
from pathlib import Path
import re

from .plai_display import Display


def _pair(value, limit):
    return (type(value) is list and len(value) == 2
            and all(type(n) is int and 0 <= n <= limit for n in value))


def publications(lines):
    """Keep only display fields. The publication clock, not the estimated end, drives replay."""
    last = -1
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            t, s = event['published'], event['score']
            if (type(t) not in (int, float) or not 0 <= t <= 1e10
                    or not math.isfinite(t) or t <= last
                    or type(s['t']) not in (int, float) or round(s['t'], 4) != t
                    or s['estimated'] is not True or s['scoreCertified'] is not False
                    or s['status'] not in ('live', 'paused', 'finished', 'contradiction')
                    or s['side'] not in (None, 'near', 'far')
                    or s['kind'] not in ('point', 'first_fault', 'let')
                    or type(s['pointCount']) is not int or not 0 <= s['pointCount'] < 2**53
                    or type(s['awarded']) is not bool or s['awarded'] != (s['team'] is not None)
                    or any(k is not None and (type(k) is not int or k not in (0, 1))
                           for k in (s['team'], s['nearTeam']))
                    or (s['nearTeam'] is not None) != (s['status'] == 'live')
                    or not _pair(s['sets'], 3) or not _pair(s['games'], 6)
                    or type(s['setScores']) is not list or len(s['setScores']) > 5
                    or not all(_pair(pair, 7) for pair in s['setScores'])
                    or type(s['points']) is not list or len(s['points']) != 2
                    or not all(re.fullmatch(r'AD|[0-9]{1,6}', p) for p in s['points'])):
                raise ValueError
            last = t
            yield {'published': t, **{k: s[k] for k in (
                'status', 'kind', 'pointCount', 'nearTeam', 'side', 'team',
                'sets', 'games', 'points', 'setScores')}}
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f'Invalid provisional publication on line {number}') from exc


def render(lines, duration=None):
    data = {'initial': Display().snapshot(), 'events': list(publications(lines))}
    if duration is not None:
        last = data['events'][-1]['published'] if data['events'] else 0
        if type(duration) not in (float,int) or not last <= duration <= 1e10:
            raise ValueError('recording ends before last publication')
        data['duration'] = duration
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(',', ':'))
    # Script element text is parsed as HTML raw text even for application/json.
    return _PAGE.replace('__PUBLICATIONS__', payload.replace('<', r'\u003c'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--duration', type=float, help='video duration in seconds, used only for replay')
    args = parser.parse_args()
    if args.log.resolve() == args.output.resolve():
        parser.error('output must differ from the input log')
    with args.log.open(encoding='utf-8') as source:
        page = render(source, args.duration)
    args.output.write_text(page, encoding='utf-8')


_PAGE = r'''<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Свуш · Повтор счёта</title>
<style>
:root{color-scheme:dark;--bg:#0b1014;--panel:#141c23;--line:#2b3741;--sub:#a8b8c2;--a:#d4fa50;--b:#77d6ff;--gold:#ffd087}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:#f4f7f9;font:500 clamp(14px,1.18vw,18px)/1.35 Arial,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(95%,1220px);margin:auto;padding:clamp(14px,3vh,40px) 0}
header,.status,.bar,.buttons,.brand,.history,.pair,.identity{display:flex;align-items:center;gap:12px}
header,.bar,.status{justify-content:space-between}
.brand{font-size:1.55em;font-weight:1000;font-style:italic;letter-spacing:-.045em}
.brand svg{width:1.27em;fill:var(--a)}
.trial{font-size:.86em;color:var(--gold);padding:.36em .8em;border:1px solid #624e32;border-radius:30px}
.status{margin:1.15em 0 .6em;flex-wrap:wrap;gap:4px}
#state{font-size:1.18em;font-weight:700}
#state[data-alert=true]{color:var(--gold)}
.muted,.history,.counter,.bar{color:var(--sub)}
.board{background:var(--panel);border:1px solid var(--line);border-radius:20px;overflow:hidden}
.grid{display:grid;grid-template-columns:37% 31% 18% 14%;align-items:center;text-align:center;padding:0 3%}
.caption{background:#10171d;padding-block:.95em;text-transform:uppercase;color:var(--sub);font-size:.78em;font-weight:bold;letter-spacing:.11em}
.caption :first-child{text-align:left}
.pair{gap:0;border-top:1px solid var(--line);position:relative;padding-block:clamp(8px,1.8vh,22px)}
.pair[data-team="0"]{--color:var(--a)}
.pair[data-team="1"]{--color:var(--b)}
.pair::before{content:"";width:6px;position:absolute;inset:0 auto 0 0;background:var(--color)}
.pair.won{background:linear-gradient(90deg,color-mix(in srgb,var(--color) 9%,transparent),transparent 66%)}
.identity{justify-content:flex-start;text-align:left;gap:clamp(8px,1.5vw,22px)}
.court{width:clamp(25px,3vw,45px);aspect-ratio:2/3;border:2px solid #6a7c88;border-radius:4px;background:linear-gradient(#6a7c88,#6a7c88) 50% 50%/100% 2px no-repeat;position:relative}
.court::before{content:"";position:absolute;left:8%;right:8%;height:39%;background:var(--color);border-radius:1px}
#near .court::before{bottom:6%}
#far .court::before{top:6%}
.name{font-size:clamp(18px,3.2vw,48px);font-weight:750;letter-spacing:-.04em}
.team{color:var(--color);font-size:clamp(13px,1.5vw,23px);font-weight:bold}
.points,.games,.sets{font-weight:750;letter-spacing:-.055em;line-height:1;text-indent:-.04em}
.points{color:var(--color);font-size:min(13vw,20vh,185px)}
.points.long{font-size:min(6.5vw,11vh,78px)}
.games,.sets{font-size:min(7.2vw,11vh,98px)}
.history{border-top:1px solid var(--line);padding:.78em 3%;gap:.75em;flex-wrap:wrap;font-size:.9em}
#sets{color:white;font-weight:700;white-space:pre-wrap;overflow-wrap:anywhere}
#event{min-height:1.8em;margin:.83em 0 .25em;line-height:1.4}
.controls{background:#11191f;border:1px solid var(--line);border-radius:16px;padding:.85em 1.2em}
.bar{font-size:.9em}
#time{color:white;font-weight:bold}
input{display:block;width:100%;margin:5px 0 9px;accent-color:var(--a);cursor:pointer;height:24px}
button,select{font:inherit;border:1px solid #34454f;background:#1c2730;color:white;border-radius:12px;height:46px;padding:0 1em;cursor:pointer}
button:disabled,select:disabled{opacity:.45;cursor:default}
button:hover:enabled,select:hover:enabled{border-color:#dae6ed}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--b);outline-offset:3px}
.buttons{gap:.55em}
#play{background:var(--a);color:#101700;font-weight:bold;border-color:transparent;min-width:9em}
#speed{margin-left:auto}
footer{font-size:.81em;text-align:center;color:var(--sub);padding-top:1em}
@media(max-width:640px){
main{width:94%;padding-top:18px}.brand{gap:6px;font-size:1.3em}.trial{font-size:11px}.board{border-radius:14px}
.caption{font-size:10px;letter-spacing:.025em}.grid{grid-template-columns:36% 30% 18% 16%}
.pair{padding-block:24px}.pair::before{width:4px}.court{display:none}
.points{font-size:15vw}.games,.sets{font-size:9vw}.name{font-size:5vw}.team{font-size:13px}
.buttons{display:grid;grid-template-columns:1fr 1fr}.buttons>*{width:100%}#speed{grid-row:1;grid-column:2}
button,select{padding:0 .4em}.history{font-size:12px}.controls{padding:.9em}
.bar{font-size:12px}.counter{font-size:13px}#event{min-height:3em}.status{margin-top:1.3em}
}
@media(max-height:520px) and (orientation:landscape){
main{padding:6px 0}header{font-size:12px}.status{margin:.4em 0}.caption,.history{padding-block:.3em}
.pair{padding-block:3px}.points{font-size:16vh}.games,.sets{font-size:10vh}.name{font-size:5vh}
.controls{padding:.4em 1em}button,select{height:36px}input{margin:0}#event{margin:.3em 0;min-height:0}
}
</style>
</head>
<body>
<main>
<header><div class="brand"><svg aria-hidden="true" viewBox="0 0 46 30"><path d="M0 26 13 6h7L7 26zm11 0L24 6h7L18 26zm11 0 9-14h7l-9 14z"/><circle cx="40" cy="5" r="5"/></svg>SWOOSH</div>
<span class="trial">Экспериментальный счёт</span></header>
<div class="status"><span id="state"></span><span id="count" class="counter"></span></div>
<section class="board" aria-label="Счёт по сторонам корта">
<div class="grid caption"><span id="ends">Сторона</span><span id="pointLabel">Очки</span><span>Геймы</span><span>Сеты</span></div>
<div class="grid pair" id="near"><div class="identity"><i class="court"></i><div><div class="name">Ближняя</div><div class="team"></div></div></div><b class="points"></b><b class="games"></b><b class="sets"></b></div>
<div class="grid pair" id="far"><div class="identity"><i class="court"></i><div><div class="name">Дальняя</div><div class="team"></div></div></div><b class="points"></b><b class="games"></b><b class="sets"></b></div>
<div class="history"><span>Завершённые сеты · А / Б</span><span id="sets"></span></div>
</section>
<div id="event" role="status"></div>
<section class="controls" aria-label="Повтор решений">
<div class="bar"><span><span id="time"></span> / <span id="end"></span></span><span id="position"></span></div>
<input type="range" id="seek" min="0" step="1" value="0" aria-label="Время повтора">
<div class="buttons">
<button id="play"></button>
<button id="prev" aria-label="Предыдущее решение">← Назад</button>
<button id="next" aria-label="Следующее решение">Далее →</button>
<select id="speed" aria-label="Скорость повтора">
<option value="1">1×</option><option value="5">5×</option><option value="10" selected>10×</option>
<option value="30">30×</option><option value="60">60×</option></select>
</div>
</section>
<footer>Повтор решений Свуш · Без видео и звука · Точность счёта не подтверждена</footer>
</main>
<script type="application/json" id="data">__PUBLICATIONS__</script>
<script>
'use strict';
const el = id => document.getElementById(id);
const {initial, events, duration: seconds} = JSON.parse(el('data').textContent);
const ticks = events.map(e => Math.round(e.published * 10000));
const duration = seconds == null ? (ticks.at(-1) || 0) : Math.round(seconds*10000);
const team = i => ['А','Б'][i];
function clock(t){
  const n = Math.floor(t / 10000);
  return [Math.floor(n / 3600), Math.floor(n / 60) % 60, n % 60]
    .map(v => String(v).padStart(2,'0')).join(':');
}
function indexAt(t){
  let a = 0, b = ticks.length;
  while(a < b){
    const i = Math.floor((a + b) / 2);
    if(ticks[i] <= t) a = i + 1;
    else b = i;
  }
  return a - 1;
}
function display(i){
  const s = i < 0 ? initial : events[i];
  let near = s.nearTeam;
  for(let k = i - 1; near == null && k >= 0; --k) near = events[k].nearTeam;
  near ??= initial.nearTeam;
  const tie = s.games[0] === 6 && s.games[1] === 6;
  el('ends').textContent = s.nearTeam == null ? 'До остановки' : 'Сторона';
  el('pointLabel').textContent = tie ? 'Тай-брейк' : 'Очки';
  for(const [name, id] of [['near',near],['far',1-near]]){
    const line = el(name);
    line.dataset.team = id;
    line.classList.toggle('won', s.team === id);
    line.querySelector('.team').textContent = 'Пара ' + team(id);
    for(const value of ['points','games','sets']){
      const field = line.querySelector('.'+value);
      field.textContent = String(s[value][id]);
      field.classList.toggle('long', field.textContent.length > 2);
    }
  }
  el('sets').textContent = s.setScores.map(pair => pair.join(' : ')).join('     /     ') || '—';
  el('count').textContent = 'Начислено очков · ' + s.pointCount;
  const labels = {live:'Повтор матча', paused:'Счёт приостановлен',
                  finished:'Модель завершила матч', contradiction:'Противоречие после финала'};
  el('state').textContent = labels[s.status];
  el('state').dataset.alert = ['contradiction','paused'].includes(s.status);
  let message = 'До первого решения Свуш';
  if(!events.length) message = 'В записи нет решений';
  else if(s.status === 'contradiction') message = 'После предполагаемого финала обнаружена игра. Счёт заморожен.';
  else if(s.status === 'finished') message = 'По оценке Свуш победила пара ' + team(s.sets[0] > s.sets[1] ? 0 : 1) + '.';
  else if(s.status === 'paused') message = 'Победитель очка неизвестен. Сохранён последний счёт.';
  else if(s.kind === 'first_fault') message = 'Ошибка первой подачи. Счёт прежний.';
  else if(s.kind === 'let') message = 'Переигровка. Счёт прежний.';
  else if(s.team != null){
    message = 'Очко пары ' + team(s.team) + ' · ' + (s.side === 'near' ? 'ближняя' : 'дальняя') + ' сторона';
    if(s.nearTeam != null && s.nearTeam !== (events[i-1] || initial).nearTeam) message += ' · Смена сторон';
  }
  el('event').textContent = message;
}
let current = 0, index = -2, playing = false, handle, previous;
function show(value){
  current = Math.max(0, Math.min(duration, Math.floor(value)));
  const n = indexAt(current);
  if(n !== index){ display(n); index = n; }
  if(current === duration) playing = false;
  el('seek').value = current;
  el('seek').setAttribute('aria-valuetext', clock(current));
  el('time').textContent = clock(current);
  el('position').textContent = (current === duration ? 'Конец записи' : 'Решения') + ' · ' + (index+1) + ' / ' + events.length;
  el('prev').disabled = !current;
  el('next').disabled = index+1 >= events.length;
  el('play').textContent = playing ? 'Ⅱ Пауза' : !current ? '▶ Начать' :
    current === duration ? '↺ Сначала' : '▶ Продолжить';
}
function jump(t){
  cancelAnimationFrame(handle);
  playing = false;
  show(t);
}
function step(now){
  if(!playing) return;
  show(current + Math.max(0, now-previous) * 10 * Number(el('speed').value));
  previous = now;
  if(playing) handle = requestAnimationFrame(step);
}
function play(){
  if(playing) return jump(current);
  if(current === duration) show(0);
  playing = true;
  previous = performance.now();
  show(current);
  handle = requestAnimationFrame(step);
}
el('end').textContent = clock(duration);
el('seek').max = duration;
for(const id of ['play','seek','speed']) el(id).disabled = duration === 0;
el('play').onclick = play;
el('seek').oninput = e => jump(Number(e.target.value));
el('prev').onclick = () => jump(ticks[indexAt(current-1)] ?? 0);
el('next').onclick = () => jump(ticks[index+1] ?? duration);
show(0);
</script>
</body>
</html>'''


if __name__ == '__main__':
    main()
