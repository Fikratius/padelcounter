"""Aggregate-only PLAI 219 post-run diagnostics on the 30 Hz direct replay.

Run python -m swoosh500.plai_rig_gaps events.jsonl SHA256 whole.json
original.json extended.json flight.jsonl angular.jsonl [--extra extra.json].
Use the mount +1 four-camera streams from the extended replay. Quality is
relative to that synthetic scene, not real ball positions. Counts use closed
windows ending at the archived visual review time, without any lag fitting.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from .plai_rig_eval import WHOLE_219, SIDES, _checked, _sealed, assess


def _index(rows, count):
    last = -1
    for row in rows:
        t = row['t']
        i = round(t*30)
        if (not last < i < count or abs(t-i/30) > 1e-7 or
                row.get('scoreEligible') is not False or
                not t <= row['readyAt'] < math.inf):
            raise ValueError('Expected ordered provisional direct replay ticks')
        last = i
        yield i, row


def _angle_good(row, point):
    # Rig mount +1. Directions are in net (length, width, height) coordinates.
    side = row['side']
    if side not in (-1, 1) or row['camera'] not in (f'{side}:0', f'{side}:1'):
        raise ValueError('Unknown quartet lens')
    x, y, z = point
    lateral = -.06 if row['camera'].endswith(':0') else .06
    delta = y-10-(.045+.03*side), x-5-lateral, z-.76
    vector = row['direction']
    norm = math.hypot(*vector)*math.hypot(*delta)
    if len(vector) != 3 or not 0 < norm < math.inf:
        raise ValueError('Invalid bearing')
    return sum(a*b for a, b in zip(vector, delta)) >= norm*math.cos(.015)


def coverage(window, original, extended, flight, angular):
    """Count endings with a matching observation, separately from release latency."""
    for scene in (original, extended):
        if (scene.get('source') != 'PLAI' or scene.get('synthetic') is not True or
                scene.get('physicalCapture') is not False or scene.get('scoreEligible') is not False):
            raise ValueError('Expected a synthetic replay')
    old, new = original['positions'], extended['positions']
    n = len(new)
    if len(old) != n or not n:
        raise ValueError('Different scene lengths')
    previous, current = set(), set()
    for i, ((stamp, p), (other, q)) in enumerate(zip(old, new)):
        if (stamp != other or not abs(stamp-old[0][0]-i/30) < .04 or
                (p is not None and p != q)):
            raise ValueError('Mismatched source frames')
        if p is not None:
            previous.add(i)
        if q is not None:
            if len(q) != 3 or not all(map(math.isfinite, q)):
                raise ValueError('Invalid centre')
            current.add(i)
    ranges, bearings = {}, {}
    for i, row in _index(flight, n):
        if i in current and math.dist(row['xyz'], new[i][1]) <= .35:
            ranges[i] = row['readyAt']
    for i, row in _index(angular, n):
        if i in current and _angle_good(row, new[i][1]):
            bearings[i] = row['readyAt']
    ends = [r['t'] for r in window['labels'] if r['kind'] == 'point'
            and r['side'] in SIDES and r['confidence'] in ('high', 'medium')]
    joined = set(ranges) | set(bearings)
    windows = []
    for duration in (.5, 2.):
        ticks = [set(range(math.ceil((t-duration)*30-1.e-8), math.floor(t*30+1.e-8)+1))
                 for t in ends]

        def hits(indices, minimum=1):
            return sum(len(w.intersection(indices)) >= minimum for w in ticks)

        def ready(indices):
            return sum(any(indices.get(i, math.inf) <= t+1.e-8 for i in w)
                       for t, w in zip(ends, ticks))

        windows.append(dict(seconds=duration, known=len(ends), originalXYZ=hits(previous),
                            extendedXYZ=hits(current), angleWithin015rad=hits(bearings),
                            rangeWithin35cm=hits(ranges), either=hits(joined),
                            neither=len(ends)-hits(joined), atLeastThreeTicksEither=hits(joined, 3),
                            angleReadyByEnd=ready(bearings), rangeReadyByEnd=ready(ranges)))
    return dict(clock='frame_index_at_30Hz', closedWindows=True, frames=n,
                angleTicksWithin015rad=len(bearings), rangeTicksWithin35cm=len(ranges),
                windows=windows)


def revised(window, updates):
    """Sensitivity only. Keep every original timestamp, order and other field."""
    rows = {r['t']: r.copy() for r in window['labels']}
    for update in updates:
        row = rows.get(update['t'])
        if (row is None or row['confidence'] != 'low' or row['side'] is not None
                or row['kind'] not in ('point', 'unclear', 'uncertain')
                or update['kind'] != 'point' or update['side'] not in SIDES
                or update['confidence'] not in ('medium', 'high')):
            raise ValueError('Expected unique upgrades to unresolved visual reviews')
        for key in ('confidence', 'side', 'kind'):
            row[key] = update[key]
    return dict(window, labels=list(rows.values()))


def evaluate(events, digest, reference, original, extended, flight, angular, extra=None):
    calls = _sealed(events, digest)
    review = json.loads(_checked(reference, WHOLE_219))['all']
    baseline = assess(calls, review)
    with flight.open() as f, angular.open() as a:
        gaps = coverage(review, json.loads(original.read_bytes()), json.loads(extended.read_bytes()),
                        map(json.loads, f), map(json.loads, a))
    result = dict(schema='plai-rig-gaps-v1', syntheticReference=True, physicalCapture=False,
                  scoreEligible=False, referenceVerified=False, forecastSha256=digest,
                  referenceSha256=WHOLE_219, baseline=baseline, coverage=gaps)
    if extra is not None:
        data = extra.read_bytes()
        updates = json.loads(data)
        result['sensitivity'] = dict(updates=len(updates), updatesSha256=sha256(data).hexdigest(),
                                     originalTimesPreserved=True,
                                     assessment=assess(calls, revised(review, updates)))
    _checked(events, digest)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events', type=Path)
    parser.add_argument('digest', help='Frozen event stream SHA-256')
    for name in ('reference', 'original', 'extended', 'flight', 'angular'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--extra', type=Path, help='Optional post-run visual review upgrades')
    print(json.dumps(evaluate(**vars(parser.parse_args())), allow_nan=False, indent=2))
