"""Post-score review. Input times from the ledger are only for display and navigation."""
import csv
import hashlib
import json
from pathlib import Path
import sys

root=Path(sys.argv[1])
def read(name):
    return json.loads((root/name).read_text())

pred=read('game28.refined.pred.json')
check=read('game28.refined.check.json')
meta=read('game28/video.json')
track=read('game28-tracks.jsonl')
if hashlib.sha256((root/'game28.refined.pred.json').read_bytes()).hexdigest()!=check['predictionSha256']:
    raise ValueError('Prediction changed')
if meta['count']!=len(track['frames']) or meta['fps']!=track['fps']:
    raise ValueError('Wrong track length')
teams={'top':'Ближние','bottom':'Дальние'}
def stamp(t):
    return f'{int(t//3600)}:{int(t//60)%60:02d}:{t%60:05.2f}'.replace('.',',')
def board(r):
    return ('Гейм '+':'.join(map(str,r['games'])) if any(r['games']) else ':'.join(r['displayPoints']))
rows=[]
diagnostic=root/'windows.json'
window_log={w['event']:w['groups'] for w in json.loads(diagnostic.read_text())['windows']} if diagnostic.exists() else {}
previous=pred['start']
for r in check['rows']:
    if r['event'] is None:
        continue
    until=r['scoreUpdate']
    starts=[p for p in pred['rallies'] if previous<=p['start']<until]
    matched=pred['rallies'][r['candidate']-1] if r['matched'] else None
    groups=window_log.get(r['event'],[])
    first=groups[0]['first'] if groups else {}
    seek=previous
    if first and 'formation_or_server_visibility' not in first['failed']:
        seek=max(previous,first['start']-1.6)
    if not first and starts:
        seek=max(previous,starts[0]['start']-1.6)
    status='Нет старта'
    if 'server_near_center' in first.get('failed',[]):
        status='Отклонено у центра'
    if starts:
        status='Концовка не определена' if all(p['t'] is None for p in starts) else 'Без сопоставления'
    if len(starts)>1:
        status=f'Стартов — {len(starts)}, без очка'
    elif starts and starts[0]['t'] is not None and starts[0]['t']>until:
        status='Концовка за интервалом'
    if matched:
        if r['credited']:
            status='Верный счёт' if r['correct'] else 'Ошибка'
        else:
            status='Без начисления'
    detail=dict(event=r['event'],update=stamp(until).split(',')[0],reference=teams[r['referenceWinner']],
                score=r['referenceScore'],observed=', '.join(stamp(p['start']) for p in starts),
                candidate=r['candidate'],estimated=teams.get(r.get('winner'),''),
                credited=board(r) if r['credited'] else '',status=status,ok=r['correct'],
                lo=previous,hi=until,seek=seek,serverX=first.get('serverX'))
    rows.append(detail)
    previous=until
with (root/'points.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f,delimiter=';',lineterminator='\n')
    w.writerow(['Очко','Обновление PARI','Победитель PARI','Счёт PARI','Старты в интервале','Оценка победителя','Начисленный счёт SWOOSH','Результат'])
    for row in rows:
        w.writerow([row[k] for k in ('event','update','reference','score','observed','estimated','credited','status')])
data=dict(start=pred['start'],end=pred['end'],fps=meta['fps'],ticks=meta['count'],frames=track['frames'],
          rallies=[{k:p.get(k) for k in ('start','t','readyAt','credited','reason','winnerSide','confidence','displayPoints','games')} for p in pred['rallies']],
          points=rows,correct=check['correctStates'],credits=check['credited'],matched=check['matched'])
template=Path(__file__).with_name('review28.html').read_text()
(root/'review.html').write_text(template.replace('/*DATA*/',json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')))
print(len(rows),'reference points,',len(pred['rallies']),'detected rally starts')
