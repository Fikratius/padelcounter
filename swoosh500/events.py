"""Import point-review signals on the exact video clock, never from scoreboard labels."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from . import catalog, reviews


def twin_events(report, camera, media_sha, model):
    """Match only the cameras that contributed rays to an uncertain or repeated event."""
    if (report.get('schema') != 'rig-pari-game-v1'
            or report.get('physicalCapture') is not False or camera not in ('C1','C2','C3','C4')
            or not re.fullmatch('[a-f0-9]{64}', media_sha)):
        raise ValueError('unsupported_twin')
    start = report['start']
    events = []

    def add(row, time_s, question):
        rays = row.get('rayIds', [])
        if not any(r.endswith('/'+camera) for r in rays):
            return
        t = round(time_s-start, 6)
        if 0 <= t < report['end']-start:
            events.append(dict(time_s=t, question=question, model_version=model))

    for point in report['rallies']:
        serve = point.get('serve') or {}
        attempts = list(serve.get('attempts') or [serve])
        restart = (serve.get('restart') or {}).get('previous')
        if restart:
            attempts.insert(0, restart)
        for shot in attempts:
            if (len(attempts) > 1 or shot.get('partialFormation') or
                    abs(shot.get('serverX', 99)) <= .30):
                add(shot, shot['start'], 'serve')
        if point.get('reviewSuggested') or point.get('confidence') == 'low':
            evidence = point.get('evidence') or {}
            question = 'net' if point.get('reason') == 'projected_tape_approach' else 'outcome'
            if reviews._number(point.get('t')):
                add(evidence, point['t'], question)
    ordered = []
    last = {}
    for item in sorted(events, key=lambda a: a['time_s']):
        if item['time_s'] - last.get(item['question'], -1) > .20:
            ordered.append(item)
            last[item['question']] = item['time_s']
    return dict(schema=1, sha256=media_sha, camera=camera, origin='virtual_twin',
                duration_s=report['end']-start, events=ordered)


def load(root, recording, duration):
    """The owner volume may have a separate, SHA-bound machine result for each original."""
    name = recording['sha'] + '.json'
    folder = Path(root)/'signals'
    if not (folder/name).exists():
        return []
    path = catalog.bounded(folder, name)
    if path.stat().st_size > 4*1024*1024:
        raise ValueError('invalid_signal')
    doc = json.loads(path.read_bytes())
    if (not isinstance(doc, dict) or doc.get('schema') != 1
            or doc.get('sha256') != recording['sha'] or doc.get('camera') != recording['camera']
            or not reviews._number(doc.get('duration_s')) or abs(doc['duration_s']-duration) > .05
            or doc.get('origin') not in ('virtual_twin','detector')
            or not isinstance(doc.get('events'), list) or len(doc['events']) > 5000):
        raise ValueError('invalid_signal')
    for item in doc['events']:
        if (not isinstance(item, dict)
                or item.keys()-{'time_s','question','model_version','probability'}
                or item.get('question') not in ('serve','net','outcome')
                or not reviews._number(item.get('time_s')) or not 0 <= item['time_s'] < duration
                or not isinstance(item.get('model_version'), str)
                or not catalog.KEY.fullmatch(item['model_version'])):
            raise ValueError('invalid_signal')
        if 'probability' in item and (item['question'] == 'outcome' or
                not reviews._number(item['probability']) or not 0 <= item['probability'] <= 1):
            raise ValueError('invalid_signal')
    return doc['events']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prediction', type=Path)
    parser.add_argument('checksums', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--model', required=True)
    args = parser.parse_args()
    model = catalog.key(args.model)
    report = json.loads(args.prediction.read_bytes())
    sums = {}
    for line in (args.checksums.read_text()+'\n'+args.checksums.with_name('replay.sha256').read_text()).splitlines():
        if not line.strip():
            continue
        sha, name = line.split(maxsplit=1)
        sums[name] = sha
    if hashlib.sha256(args.prediction.read_bytes()).hexdigest() != sums.get(args.prediction.name):
        raise ValueError('prediction checksum missing or changed')
    args.destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    for camera in ('C1','C2','C3','C4'):
        sha = sums[report['replay']['id']+'/'+camera+'.mp4']
        signals = twin_events(report, camera, sha, model)
        (args.destination/(sha+'.json')).write_text(json.dumps(signals, indent=2)+'\n')
        print(camera, len(signals['events']), signals['events'][:1])


if __name__ == '__main__':
    main()
