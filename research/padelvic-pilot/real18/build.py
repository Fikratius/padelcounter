import json,html,collections
from pathlib import Path
load=lambda p: json.loads(Path(p).read_text())
raw=load('real12/replay.json')['rows']
extra=load('real14/eval.json')['rows']
aud={c['id']:c for c in load('real16/results.json')['padelvic']['cases']}
old={c['id']:c['reference'] for c in load('real13/audit.json')}
trace={r['id']:r for r in load('real17/data.json')['rows']}
detail={2:'На подходе были данные двух камер, падение подтвердили по одной.',12:'В решающий момент нет устойчивой пары ракурсов; в кадре также есть второй неподвижный мяч.',20:'После касания сетки не хватает общего обзора; точное положение зависит от синхронизации.',22:'Не восстановлен решающий участок движения, по которому можно отличить касания.',36:'Уточнённая концовка: при разных сдвигах камер не подтверждены два отскока.',52:'На подходе мяч виден, но в решающий интервал нет общей видимости двух камер при всех 7 проверенных сдвигах.',10:'Исходное окно обрезает часть траектории; точный решающий контакт не реконструирован.',17:'Короткий пролёт реконструирован, но решающее касание после него не восстановлено.'}
esc=lambda s:html.escape(str(s))
def ts(t):
 n=round(t*100)
 return f'{n//6000:02d}:{n%6000/100:05.2f}'
def button(t):return f'<button type="button" class="time" data-t="{t}">{ts(t)}</button>'
def interval(t):
 if isinstance(t,(int,float)):return button(t)
 if isinstance(t,list):return '–'.join(map(button,t))
 return '—'
def duration(arr):
 total=0;last=0
 for a,b in sorted(arr):total+=max(0,b-max(a,last));last=max(last,b)
 return ts(total)
side=lambda x:'дальняя пара' if x==1 else 'ближняя пара'
def out(verdict):
 if verdict is None: return 'Нет прогона для базового окна.'
 d=verdict.get('decision')
 if d:return f'+1: {side(d["winnerSide"])}; начисление {ts(d["readyAt"])}. {d["reason"]}.'
 return 'Без решения. '+(verdict.get('abstention') or '')
rows=[]
for r in raw:
 i=r['id']; m=r['modes']['0.12']; v=m.get('verdict'); a=aud.get(i); rr=(a or {}).get('reference')
 t=rr.get('t') if isinstance(rr,dict) else rr
 if i in (10,17):
  t=old[i]['t']; note=old[i]['reason'].removeprefix('ручная сверка: '); winner=old[i]['winner']
 else:
  note=rr.get('note','') if isinstance(rr,dict) else ''
  winner=rr.get('winner') if isinstance(rr,dict) else None
 ref=('Видеосверка: '+side(winner)+'. ' if winner else '')+note if note else 'Победитель не размечен.'
 outcome=out(v)
 if i==36:outcome+=' Уточнённая концовка отдельно прогнана: без решения.'
 n=len(trace.get(i,{}).get('handoffs',[]))
 rows.append((i,r['startframe']/50,r['endframe']/50,t,outcome,ref,detail.get(i,''),n,'review' if note else 'unreviewed'))
for r in extra:
 i=r['id']; v=r['compare']['25']['filtered']; ref=r['ref']
 note={'no_point':'У маркера нет подтверждённого очка. ','active_unresolved':'Игра идёт, концовка не подтверждена. ','unreviewed':'Победитель не размечен. '}.get(ref['state'],'')+ref['note']
 rows.append((i,r['start'],r['end'],r['marker'],out(v),note,'В колонке времени выделен диагностический маркер, не момент начисления.',len(v['handoffs']),'review' if ref['state']=='no_point' else 'unreviewed'))
assert len(rows)==68
windows=[(a,b) for i,a,b,*_ in rows];tested=[(a,b) for i,a,b,*_ in rows if i>100 or i in trace]
assert duration(windows)=='09:41.26' and duration(tested)=='09:00.46'
urls={'Panasonic':'https://www.dropbox.com/scl/fi/hrzytt71wc92zaq8oq0fh/panasonic_final.mp4?dl=0&rlkey=vhj3rp9xbmxhemmx24bkfnu55','GoPro':'https://www.dropbox.com/scl/fi/pnzk74zghdxtybd9zb62a/gopro.mp4?dl=0&rlkey=k3agl6p3ntigncx0dbu0jwu2e'}
template='''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>SWOOSH / PadelVic: сверка с Panasonic</title><style>
:root{color-scheme:dark;--txt:#f1f6fc;--soft:#aabed2;--line:#314255;--acc:#bef580}*{box-sizing:border-box}body{margin:0;background:#101921;color:var(--txt);font:16px/1.5 system-ui,sans-serif}main{max-width:1180px;margin:auto;padding:28px 18px 40px}h1{font-size:clamp(28px,5vw,47px);line-height:1.04;margin:12px 0 16px}h2{font-size:21px;margin:0 0 10px}p{margin:8px 0 14px}a{color:var(--acc)}.muted,small{color:var(--soft)}.panel{background:#16242f;border:1px solid var(--line);border-radius:16px;padding:16px;margin:14px 0}.numbers{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px}.numbers div{border-top:1px solid var(--line);padding:10px}.numbers strong{display:block;color:var(--acc);font-size:23px}.tablewrap{overflow:auto}table{width:100%;border-collapse:collapse;min-width:780px}td,th{text-align:left;vertical-align:top;padding:9px;border-bottom:1px solid var(--line)}th{font-size:13px;color:var(--soft)}td:first-child{width:44px}td:nth-child(2){width:190px}button{cursor:pointer;color:var(--acc);background:#26384a;border:0;border-radius:4px;padding:2px 6px;font:inherit}button.time{font-variant-numeric:tabular-nums;font-size:13px}video{display:block;width:min(100%,760px);max-height:44vh;background:#000;margin-top:8px}div[hidden],tr[hidden],video[hidden]{display:none}
</style></head><body><main>
<div class="muted">SWOOSH · рабочая сверка с оригиналом</div><h1>Что Свуш увидел на записи Panasonic</h1>
<p>Реальный любительский матч PadelVic. Для реконструкции взяты записи Panasonic и GoPro. Свуш затем получил проекции в <b>виртуальные четыре камеры 2+2</b>, а не видео с реального устройства на сетке. Ручная сверка по видео не является официальным счётом матча.</p>
<div class="numbers"><div><strong>73:08.04</strong>полный оригинал</div><div><strong>09:41.26</strong>68 отобранных отрезков</div><div><strong>09:00.46</strong>59 отрезков с базовым прогоном 2+2</div><div><strong>22:24.00</strong>конец последнего отрезка</div></div>
<p class="muted">Основных отрезков 54 (08:17.26 суммарно, последний до 17:32.22); из них 45 с прогоном. Ещё 14 отрезков по 6 секунд (01:24) прогнаны как диагностика, в них есть паузы. Длительности окон не равны чистому игровому времени. Уточнённые пересмотры концовок не прибавлены повторно.</p>
<section class="panel"><h2>Оригинал и переход по времени</h2>
<p><a target="_blank" rel="noopener" href="@PAN@">Panasonic в Dropbox</a> · <a target="_blank" rel="noopener" href="@GP@">GoPro в Dropbox</a> · <a target="_blank" rel="noopener" href="https://github.com/UPC-ViRVIG/PadelVic#captured-datasets">Страница авторов</a></p>
<p>Можно смотреть в Dropbox и перематывать по таблице. Или выбери скачанный <b>panasonic_final.mp4</b> на компьютере: кнопки времени будут сразу перематывать видео. Файл никуда не отправляется. Таймкоды привязаны к Panasonic, не к GoPro.</p>
<input aria-label="Локальный исходник Panasonic" id="file" type="file" accept="video/mp4,.mp4"><video id="video" controls preload="metadata" hidden></video><p class="muted" id="notice" role="status">Нажми таймкод, чтобы увидеть его здесь.</p>
</section>
<section class="panel"><h2>Свечи: что подтверждено</h2><p>Для короткой невидимой дуги есть проверка совместимости участков траектории. Она сверяет направление, ожидаемое положение и пролёт над сеткой, но пока используется как диагностика, а не как подтверждённый подхват в механизме счёта. Если разрыв больше 480 мс, текущая проверка его не связывает. Нет подтверждённых подхватов в основном прогоне: 36 смен стороны в данных, 32 с разрывом более 480 мс. Это не число реальных свечей или промахов.</p>
<p>Для просмотра: <b>отрезок №2</b>, метка высокого мяча @LOB@. Очко в том же розыгрыше Свуш начислил в @NET@ за удар в сетку, а не потому, что распознал высокую дугу. Отдельной размеченной контрольной серии реальных свечей ещё нет.</p></section>
<section class="panel"><h2>Все таймкоды и решения</h2><p><label><input id="filter" type="checkbox"> Только отрезки с ручными наблюдениями</label></p>
<div class="tablewrap"><table><thead><tr><th>№</th><th>Окно · метка</th><th>Что решил Свуш 2+2</th><th>Видеосверка и причина пропуска</th></tr></thead><tbody>@ROWS@</tbody></table></div></section>
</main><script>
const f=document.querySelector('#file'),v=document.querySelector('#video'),s=document.querySelector('#notice');let url,t;
function seek(){if(v.readyState&&Number.isFinite(t)){if(t>v.duration){s.textContent='Выбранный файл заканчивается раньше таймкода.';return;}v.currentTime=t;}}
v.addEventListener('loadedmetadata',seek);
f.addEventListener('change',()=>{const file=f.files[0];if(!file)return;if(url)URL.revokeObjectURL(url);url=URL.createObjectURL(file);v.hidden=false;v.src=url;s.textContent='Выбран файл: '+file.name;});
document.addEventListener('click',e=>{const b=e.target.closest('button[data-t]');if(!b)return;t=Number(b.dataset.t);s.textContent='Отметка Panasonic: '+b.textContent+(url?'':' · Перемотай оригинал или выбери локальный MP4.');seek();s.scrollIntoView({block:'center'});});
document.querySelector('#filter').addEventListener('change',e=>document.querySelectorAll('tr[data-kind]').forEach(r=>r.hidden=e.target.checked&&r.dataset.kind!=='review'));
</script></body></html>'''
trs=[]
for i,a,b,t,o,r,why,n,k in rows:
 trs.append(f'<tr id="case{i}" data-kind="{k}"><td>{i}</td><td>{interval([a,b])}<br><small>Метка:</small> {interval(t)}</td><td>{esc(o)}</td><td>{esc(r)}'+(f'<br><small>{esc(why)}</small>' if why else '')+'</td></tr>')
file=Path('SWOOSH-Panasonic-timeline.html')
file.write_text(template.replace('@PAN@',esc(urls['Panasonic'])).replace('@GP@',esc(urls['GoPro'])).replace('@LOB@',button(29.02)).replace('@NET@',button(37)).replace('@ROWS@','\n'.join(trs)))
print(file,collections.Counter(k for *_,k in rows),duration(windows),duration(tested))
