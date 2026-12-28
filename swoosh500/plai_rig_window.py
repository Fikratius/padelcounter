"""Post-run check of one continuous, separately reviewed interval.

Called in a separate process. Preserve the feeds and first faults as possible
competing anchors, even when an adjacent real point becomes ambiguous.
"""
import argparse
import json
from pathlib import Path

from .plai_rig_eval import _checked, _sealed, assess


def window(data):
    labels = []
    if (len(data['points']) != data['point_count']
            or data['clear_lets'] or not data['points']):
        raise ValueError('Expected a complete review without lets')
    for index, q in enumerate(data['points'], 1):
        if q['index'] != index or q['winner'] not in ('near','far') or q['start'] > q['end']:
            raise ValueError('Missing or invalid reviewed play')
        confidence = q['confidence']
        labels.append(dict(t=q['end'], kind='point', side=q['winner'],
                           confidence='medium' if confidence == 'medium-high' else confidence))
    for t in data['apparent_first_faults']:
        labels.append(dict(t=t, kind='first_fault', side=None, confidence='medium'))
    for q in data['other_events']:
        if q['type'] == 'feed':
            labels.append(dict(t=q['time'], kind='feed', side=None, confidence='medium'))
        elif q['type'] == 'excluded boundary rally' and q['time'] >= data['interval_seconds'][1]:
            continue
        elif q['type'] != 'pause':
            raise ValueError('Unaccounted event')
    return dict(bounds=data['interval_seconds'], labels=sorted(labels, key=lambda r:r['t']))


def evaluate(events, digest, reference, pin):
    calls = _sealed(events, digest)
    w = window(json.loads(_checked(reference, pin)))
    result = dict(forecastSha256=digest, reviewSha256=pin, scoreEligible=False,
                  independentTest=False, **assess(calls,w))
    _checked(events, digest)
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('events', type=Path)
    cli.add_argument('digest')
    cli.add_argument('reference', type=Path)
    cli.add_argument('pin')
    print(json.dumps(evaluate(**vars(cli.parse_args())), indent=2))
