"""Post-forecast only. Compare sealed decisions with separate manual reviews.

Event comparisons are chronological and one-to-one. Missing predictions
remain in the denominator. Pixel errors use only manually visible centres.
No unannotated instant is assumed to be a negative.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from .plai_twin_review import compare, simulate


def checked(path, digest):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError('Forecast checksum mismatch')
    rows = [json.loads(r) for r in payload.splitlines()]
    if any(r.get('scoreEligible') is not False for r in rows):
        raise ValueError('Only provisional forecasts are admissible')
    return rows


def locations(track, labels):
    pred = {r['frame']:r for r in track}
    if len(pred) != len(track) or len({r['frame'] for r in labels}) != len(labels):
        raise ValueError('Duplicate pixel frame')
    visible = [r for r in labels if r['x'] is not None and r['y'] is not None]
    errors = [math.hypot(r['x']-p['x'],r['y']-p['y']) for r in visible
              if (p:=pred.get(r['frame'])) is not None]
    return dict(sampled=len(labels), visible=len(visible), within5px=sum(x<=5 for x in errors),
                outside5px=sum(x>5 for x in errors), missing=len(visible)-len(errors))


def outcomes(events, labels):
    if any(not 0<=e['t']<=e['availableAt'] or e['side'] not in ('near','far',None) for e in events):
        raise ValueError('Invalid event')
    if any(b['t']<=a['t'] or b['availableAt']<a['availableAt'] for a,b in zip(events,events[1:])):
        raise ValueError('Unordered events')
    result = compare(events,[],labels)
    return dict(known=result['known'], automatic=result['automatic'],
                proposed=len(events), switches=simulate(events,change_ends=True),
                fixed=simulate(events,change_ends=False), scoreCertified=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['locations','outcomes'])
    p.add_argument('forecast',type=Path)
    p.add_argument('sha256')
    p.add_argument('labels',type=Path,nargs='+')
    args = p.parse_args()
    rows = checked(args.forecast,args.sha256)
    truth = [r for path in args.labels for r in json.loads(path.read_text())]
    function = locations if args.mode == 'locations' else outcomes
    print(json.dumps(function(rows,truth),indent=2,allow_nan=False))
