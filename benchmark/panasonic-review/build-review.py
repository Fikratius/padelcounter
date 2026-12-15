"""Build immutable machine observations and blank human review windows.
Author intervals are navigation aids, not certified points. Include every gap
and the entire unlabelled tail; no prefilled historical winner labels."""
import json,math
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
r=json.loads((ROOT/'benchmark/source_vision/results/score-closure-v5-20261215/live-final.json').read_text())
ref=json.loads((ROOT/'benchmark/source_vision/reference_inventory.json').read_text())['rows']
net=json.loads((HERE/'net-motion-scan.json').read_text())
duration=r['metrics']['frames']/50
def clock(t):return f'{int(t)//3600:02d}:{int(t)%3600//60:02d}:{int(t)%60:02d}'
def span(a,b):return clock(math.floor(a))+' – '+clock(math.ceil(b))
episodes=[]
def add(id,a,b,kind):
 if b<=a:return
 episodes.append(dict(id=id,start=a,end=b,timecode=span(a,b),kind=kind,events=[]))
last=0;gap=0
for q in ref:
 if q['start']>last:
  gap+=1;add(f'G{gap:03}',last,q['start'],'Промежуток между авторскими интервалами')
 add(f'P{q["id"]:03}',q['start'],q['end'],'Авторский интервал (не подтверждённое очко)')
 last=q['end']
i=0
while last<duration:
 i+=1;end=min(duration,last+20);add(f'T{i:03}',last,end,'Неразмеченный участок (20 с)');last=end
assert episodes[0]['start']==0 and abs(episodes[-1]['end']-duration)<1e-8
assert all(abs(a['end']-b['start'])<1e-8 for a,b in zip(episodes,episodes[1:]))
ending={e['id']:e for e in r['pointEnding']['events']}
types={
 'unlinked_end_candidate':('Возможное окончание','Счёт не изменён','Обрыв движения после активности; нет связанного розыгрыша.'),
 'rally_end_candidate':('Возможное окончание активного эпизода','Счёт не изменён','Не установлен победитель; возможны ошибка подачи, переигровка или продолжение.'),
 'rally_start_candidate':('Два направленных навстречу полёта','Предполагаемое начало розыгрыша','Не доказана идентичность мяча и законность подачи.'),
 'exchange_candidate':('Предполагаемый обмен ударами','Активный эпизод','Направления полёта с двух половин; контакт ракетки не подтверждён.'),
 'serve_attempt_candidate':('Возможная подача','Попытка подачи, исход неизвестен','Полёт из зоны подающего; не проверены законность и номер попытки.'),
 'tracking_gap':('Потеря наблюдений мяча','Неопределённость','Возможны продолжение, конец или ошибка/let подачи.'),
 'mono_support_candidate':('Совместимый одиночный луч','Поддержка движения','Монокулярный луч не подтверждает глубину или контакт.'),
 'pause_candidate':('Признаки паузы','Предполагаемая пауза','Пауза не определяет победителя.'),
 'review':('Активный эпизод без исхода','Проверка, очко не начислено','Контур не получил достаточное подтверждение исхода.'),
 'ground_bounce_candidate':('Возможный отскок от пола','Очко не начислено','Один отскок не завершает розыгрыш.'),
 'impulse_only':('Возможный резкий импульс','Контакт не подтверждён','Нет измеренной позиции головки ракетки.'),
 'net_motion_candidate':('Замедление/разворот возле сетки','Дополнительная гипотеза','Возможен контакт с сеткой, полом, ракеткой или другим мячом.'),
}
all_events=[]
def append(e,lane,i):
 kind=e.get('kind',e.get('status','unknown'))
 det,decision,why=types.get(kind,(kind,'Нет подтверждённого начисления','См. исходные данные события.'))
 detail=ending.get(e.get('endingId'))
 if detail:
  why+=f" Наблюдений движения: {detail['ballMotionSamples']}; остановка игроков: {'да' if detail.get('evidence',{}).get('quiet') else 'нет'}."
 if kind=='tracking_gap' and 'lastBallTime' in e:why+=' Последнее положение: '+clock(e['lastBallTime'])+'.'
 if e.get('reason')=='exchange_timeout_without_outcome':why+=' Истёк срок поддержки активного обмена.'
 if e.get('reason')=='new_exchange_before_resolution':why+=' Новый обмен до установления исхода предыдущего.'
 if kind=='net_motion_candidate':why+=f" Скорость в направлении сетки изменилась: {abs(e['approachVelocity'][1]):.1f} → {abs(e['postVelocity'][1]):.1f} м/с."
 t=e['t'];ready=e.get('readyAt',t)
 all_events.append(dict(id=e.get('id',lane+':'+str(i)),lane=lane,t=t,timecode=clock(t),readyAt=ready,decisionTime=clock(ready),kind=kind,detected=det,decision=decision,why=why,raw=e,linkedEvidence=detail))
for i,e in enumerate(r['segmentation']['events']):append(e,'segmentation',i)
# Serve & pointEnding are already represented by segmentation events; retain
# linked raw point-ending evidence and standalone unrepresented events.
linked={e['raw'].get('endingId') for e in all_events}
for i,e in enumerate(r['pointEnding']['events']):
 if e['id'] not in linked:
  append(dict(e,kind='unlinked_end_candidate'),'pointEnding',i)
for lane in ('racketAudit','terminalBounce','mixedBounce'):
 for i,e in enumerate(r[lane]['events']):append(e,lane,i)
for i,e in enumerate(r['automaticScore']['reviews']):append(e,'automaticScore',i)
for i,e in enumerate(net['events']):append(e,'netMotion_new',i)
all_events.sort(key=lambda e:(e['t'],e['readyAt'],e['id']))
for e in all_events:
 q=next((q for q in episodes if q['start']<=e['t']<q['end']),None)
 assert q is not None,e
 q['events'].append(e)
assert sum(len(q['events']) for q in episodes)==len(all_events)
payload=dict(schema='swoosh-panasonic-review-v1',dataset='panasonic_final.mp4:219402:50',duration=duration,frames=r['metrics']['frames'],fps=50,baseline='858ab1a / score-closure-v5 full perception replay',newLane='net-motion direct virtual ray scan',limitations=['Авторские интервалы только для навигации.','Неизвестны фактические границы полного матча, начальные команды и полный счёт.','Наблюдения смоделированы из внешних камер; не физические камеры SWOOSH.','Разметка пользователя отделена от машинных гипотез.'],episodes=episodes)
(HERE/'episodes.json').write_text(json.dumps(payload,ensure_ascii=False,separators=(',',':'))+'\n')
print(json.dumps(dict(episodes=len(episodes),groups=dict(Counter(q['id'][0] for q in episodes)),events=len(all_events),first=next(q for q in episodes if q['id']=='P001')),ensure_ascii=False))
