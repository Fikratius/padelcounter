"""Diagnostic side-to-pair mapping from sustained jersey observations.

In the calibrated PLAI view pair 0 wears black and white, pair 1 green
and blue. The normal Display is driven in fixed pair order after conversion.
There is no assumption about broadcast row identity, server or score.
"""
import argparse
from collections import deque
import json
import math
from pathlib import Path

from .plai_display import Display
from .plai_from_video import digest
from .plai_jerseys import HZ
from .plai_reaction import write
from .plai_terminal_review import checked


def candidate(row):
    """A court-side vote requires both distinctive shirts across the net."""
    picks = []
    for key, minimum in [('black', 27), ('green', 6)]:
        hits = row[key]
        if not hits:
            return None
        strength, x, y = hits[0]
        if not (math.isfinite(strength) and 0 <= x < 480 and 0 <= y < 270):
            raise ValueError('Invalid jersey measurement')
        if (strength < minimum or 54 <= y <= 65 or
                (x < 169 and y < 78) or (x >= 311 and y < 43)):
            return None
        picks.append(y > 65)
    if picks[0] != picks[1]:
        return int(picks[1])
    return None


def orientation(rows):
    """Six seconds of past votes. Do not propagate stale or disputed maps."""
    window = deque(maxlen=6*HZ)
    for i, row in enumerate(rows):
        if (type(row['tick']) is not int or row['tick'] != i
                or row.get('scoreEligible') is not False):
            raise ValueError('Expected consecutive provisional jersey frames')
        vote = candidate(row)
        window.append(vote)
        votes = [window.count(k) for k in (0, 1)]
        majority = int(votes[1] > votes[0])
        enough = votes[majority] >= HZ and votes[majority] >= .8*sum(votes)
        fresh = majority in list(window)[-2*HZ:]
        disputed = list(window)[-3:].count(1-majority) >= 2
        yield dict(tick=i, nearPair=majority if enough and fresh and not disputed else None,
                   vote=vote, scoreEligible=False)


def score(events, order):
    board = Display(golden=True, change_ends=False)
    last = -1
    for index, item in enumerate(events, 1):
        t, at = item['t'], item['availableAt']
        tick = math.floor(t*HZ+1e-5)
        if (item.get('scoreEligible') is not False or not 0 <= t <= at
                or t <= last or tick >= len(order) or order[tick]['tick'] != tick
                or order[tick].get('scoreEligible') is not False
                or item['side'] not in ('near', 'far', None)):
            raise ValueError('Invalid event or pair clock')
        last = t
        near = order[tick]['nearPair']
        pair = None
        if item['side'] is not None and near is not None:
            pair = near if item['side'] == 'near' else 1-near
        # 'near' here always occupies ledger column 0, independent of court end.
        snapshot = board.push(at, ('near', 'far')[pair] if pair is not None else None)
        snapshot.pop('nearTeam')
        snapshot.pop('side')
        yield dict(seq=index, t=t, availableAt=at, side=item['side'], nearPair=near,
                   pair=pair, provisional=snapshot, scoreEligible=False)


def describe(order, decisions):
    mapped = [row['nearPair'] for row in order if row['nearPair'] is not None]
    pairs = [x['pair'] for x in decisions]
    return dict(schema='plai-pair-review-v1', role='end_view_only',
                audioUsed=False, scoreCertified=False, scoreEligible=False,
                convention=['black_white', 'green_blue'], physicalCapture=False,
                samples=len(order), votes=[sum(r['vote'] == k for r in order) for k in (0, 1)],
                resolved=len(mapped), switches=sum(a != b for a, b in zip(mapped, mapped[1:])),
                calls=len(decisions), assigned=len(pairs)-pairs.count(None),
                last=decisions[-1]['provisional'] if decisions else None)


def run(shirts, shirts_sha, events, events_sha, out):
    order = list(orientation(checked(shirts, shirts_sha)))
    decisions = list(score(checked(events, events_sha), order))
    summary = describe(order, decisions)
    out.mkdir(parents=True, exist_ok=False)
    write(out/'pairs.jsonl', decisions)
    summary.update(shirtsSha256=shirts_sha, eventsSha256=events_sha,
                   ledgerSha256=digest(out/'pairs.jsonl'))
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('shirts', 'shirts_sha', 'events', 'events_sha', 'out'):
        p.add_argument(key, type=str if key.endswith('_sha') else Path)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))
