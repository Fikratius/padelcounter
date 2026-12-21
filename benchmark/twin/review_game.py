"""Post-inference review with five local videos. No lookup of reference data by the engine."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


REASONS = {
    'lateral_flight_then_retrieval': 'Мяч летит поперёк своей половины, затем партнёры передают его друг другу.',
    'wide_bounce_then_chase': 'Низкий мяч у боковой стены. Защитник догоняет его уже в глубине корта.',
    'partial_retry_then_corner_chase': 'Вторая попытка видна частично. Принимающий отходит в угол. Ответный удар не виден.',
    'serve_then_corner_chase': 'После диагональной подачи принимающий отходит к стеклу. Возврат не виден.',
    'projected_tape_approach': 'По траектории мяч идёт на высоте ленты. Само касание не видно.',
    'back_glass_before_floor': 'По оценке траектории мяч достиг заднего стекла до пола.',
    'interception_then_wide_chase': 'После перехвата соперник уходит к стене. Исход оценён по игрокам, удар скрыт.',
    'crossing_then_low_chase': 'После перелёта через сетку мяч виден низко, защитник отходит в глубину.',
    'unknown_ending': 'Для решения не хватило наблюдений.',
    'competing_outcomes': 'Наблюдения допускают несколько исходов.',
}


def stamp(t):
    if t is None:
        return '—'
    return f'{int(t//3600)}:{int(t//60)%60:02d}:{t%60:05.2f}'.replace('.', ',')


def build(root, clip):
    def read(name):
        return json.loads((root / name).read_text())

    report = read(clip+'.refined.check.json')
    raw = (root / (clip+'.refined.pred.json')).read_bytes()
    if hashlib.sha256(raw).hexdigest() != report['predictionSha256']:
        raise ValueError('prediction changed')
    pred = json.loads(raw)
    track, video = read(clip+'-tracks.jsonl'), read(clip+'/video.json')
    if len(track['frames']) != video['count'] or track['fps'] != video['fps']:
        raise ValueError('incompatible tracks')
    sides = {-1: 'Ближние', 1: 'Дальние', None: '—'}
    ref = {'top': sides[-1 if pred['nearTeam'] == 0 else 1],
           'bottom': sides[1 if pred['nearTeam'] == 0 else -1]}
    cards = []
    for row in report['rows']:
        if row['event'] is None:
            continue
        r = pred['rallies'][row['candidate']-1] if row['matched'] else {}
        serve = r.get('serve', {})
        restart = serve.get('restart', {}).get('previous', {})
        attempts = [q['start'] for q in restart.get('attempts', []) + serve.get('attempts', [])]
        score = '—'
        if r.get('credited'):
            score = 'Гейм' if any(r['games']) else ':'.join(r['displayPoints'])
        reason = r.get('reason', 'unknown_ending')
        cards.append(dict(number=len(cards)+1, event=row['event'], update=row['scoreUpdate'],
                          winner=sides[r.get('winnerSide')], reference=ref[row['referenceWinner']],
                          referenceScore=row['referenceScore'], score=score,
                          attempts=attempts, restart=bool(restart), terminal=r.get('t'), ready=r.get('readyAt'),
                          confidence=r.get('confidence'), gap=r.get('coverageGap'), ok=row['correct'],
                          note=REASONS.get(reason, reason)))
    with (root/'points.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        out = csv.writer(stream, delimiter=';', lineterminator='\n')
        out.writerow(['№', 'Очко PARI', 'Попытки подачи', 'Оценка концовки', 'Решение готово',
                      'SWOOSH', 'Счёт в гейме', 'Обновление PARI', 'Победитель PARI', 'Табло PARI',
                      'Совпадение', 'Уверенность', 'Основание оценки'])
        for c in cards:
            out.writerow([c['number'], c['event'], ' / '.join(map(stamp, c['attempts'])), stamp(c['terminal']),
                          stamp(c['ready']), c['winner'], c['score'], stamp(c['update']), c['reference'],
                          c['referenceScore'], 'Да' if c['ok'] else 'Нет', c['confidence'], c['note']])
    data = dict(clip=clip, fps=track['fps'], frames=track['frames'], cards=cards,
                start=pred['start'], end=pred['end'], correct=report['correctStates'])
    template = Path(__file__).with_suffix('.html').read_text()
    (root/'review.html').write_text(template.replace('/*RESULT*/',
        json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--clip', default='game28')
    args = parser.parse_args()
    build(args.root, args.clip)
