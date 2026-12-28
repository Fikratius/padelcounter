"""Separate evaluator for a frozen end-view ledger, including unresolved plays.

The manual ledger and centre annotations are used only here, after inference.
Never treat an unknown winner as a correct prediction. Never bridge an unknown
to claim that subsequent scores were correct. A side is relative to the camera.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from .plai_attempt_review import run as review_attempts
from .plai_from_video import digest
from .plai_play_review import match
from .plai_terminal_review import checked, locations


def sequence(rows, calls):
    """Match to all observed events first, including uncertain endpoints."""
    if any(not math.isfinite(r['t']) or r['t'] < 0 or r['kind'] not in
           ('point', 'unclear', 'first_fault', 'feed') or r['confidence'] not in
           ('high', 'medium', 'low') for r in rows):
        raise ValueError('Invalid review label')
    if any(a['t'] >= b['t'] for a, b in zip(rows, rows[1:])):
        raise ValueError('Duplicate or disordered manual events')
    if any(c['side'] not in ('near', 'far', None) for c in calls):
        raise ValueError('Unexpected predicted court side')
    links = match(rows, calls, 't', 2)
    attempts = Counter()
    results = Counter()
    observed = ordinal = consecutive = longest = 0
    last = -1
    for i, row in enumerate(rows):
        j = links.get(i)
        known = (row['confidence'] != 'low' and row['kind'] == 'point'
                 and row['side'] in ('near', 'far'))
        if row['kind'] in ('feed', 'first_fault'):
            k = row['kind']
            results[k] += 1
            if j is not None:
                results['callsOn_'+k] += 1
            continue
        if known:
            group = row['confidence']
            attempts[group] += 1
            if j is not None:
                attempts[group+'Matched'] += 1
                attempts[group+'Correct'] += int(calls[j]['side'] == row['side'])
        else:
            results['unresolved'] += 1
            results['callsOnUnresolved'] += int(j is not None)
        if known and j is not None and calls[j]['side'] == row['side']:
            if observed == ordinal == j:
                ordinal += 1
            consecutive = consecutive+1 if consecutive and j == last+1 else 1
            longest = max(longest, consecutive)
            last = j
        else:
            consecutive = 0
        observed += 1
    return dict(calls=len(calls), reviewedRallies=observed, known=dict(attempts),
                other=dict(results), withoutNearbyLabel=len(calls)-len(links),
                timedWinnerPrefix=ordinal, longestTimedRun=longest,
                fullSequence=bool(observed and ordinal == observed == len(calls)),
                toleranceSeconds=2, certified=False)


def evaluate(source, summary_sha, labels):
    result = review_attempts(source, summary_sha, labels)
    groups = json.loads(labels.read_text())
    if len(groups) != 1:
        raise ValueError('Use one stitched whole-recording review')
    summary = json.loads((source/'summary.json').read_text())
    calls = checked(source/'events.jsonl', summary['outputs']['events.jsonl'])
    window = next(iter(groups.values()))
    lo, hi = window['bounds']
    result['sequence'] = sequence(window['labels'], [c for c in calls if lo <= c['t'] < hi])
    return result


def pixels(original, replacement, centers):
    old = json.loads((original/'summary.json').read_text())
    new = json.loads((replacement/'summary.json').read_text())
    if (new['sourceTrack'] != old['outputs']['track.jsonl']
            or new['packetsSha256'] != old['packetsSha256']
            or any(r['audioUsed'] is not False or r['scoreEligible'] is not False for r in [old, new])):
        raise ValueError('Unpaired source tracks')
    annotations = json.loads(centers.read_text())
    changes = checked(replacement/'changes.jsonl', new['outputs']['changes.jsonl'])
    frames = {c['frame'] for c in changes}
    for a in annotations:
        if (type(a['frame']) is not int or not 0 <= a['frame'] < old['frames']
                or (a['x'] is None) != (a['y'] is None)
                or (a['x'] is not None and not (0 <= a['x'] < 960 and 0 <= a['y'] < 540))):
            raise ValueError('Invalid visual centre')
    subset = [a for a in annotations if a['frame'] in frames]
    report = dict(centersSha256=digest(centers), changes=len(frames))
    for name, path, meta in [('original', original, old), ('replacement', replacement, new)]:
        track = checked(path/'track.jsonl', meta['outputs']['track.jsonl'])
        report[name] = dict(reviewed=locations(track, annotations), changed=locations(track, subset))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    scores = commands.add_parser('score')
    scores.add_argument('source', type=Path)
    scores.add_argument('summary_sha')
    scores.add_argument('labels', type=Path)
    points = commands.add_parser('ball')
    for key in ('original', 'replacement', 'centers'):
        points.add_argument(key, type=Path)
    args = vars(p.parse_args())
    method = evaluate if args.pop('command') == 'score' else pixels
    print(json.dumps(method(**args), allow_nan=False, indent=2))
