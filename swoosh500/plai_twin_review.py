"""Compare locked Twin proposals with independent review, in a separate process.

Run only *after* freezing events and dense predictions. The optional changes
file contains numeric score changes extracted for diagnostics, never for fit.
"""
import argparse
import json
from pathlib import Path

from benchmark.plai_blind.replay import sha, save
from benchmark.plai_review.referee import _pair, _control
from .plai_display import Display


def forecast(path, digest):
    if sha(path) != digest:
        raise ValueError('prediction digest mismatch')
    rows = [json.loads(row) for row in path.read_text().splitlines()]
    if any(r.get('scoreEligible') is not False for r in rows):
        raise ValueError('expected provisional forecasts only')
    return rows


def simulate(events, *, change_ends):
    screen = Display(golden=True, change_ends=change_ends)
    for event in events:
        if not 0 <= event['t'] <= event['availableAt']:
            raise ValueError('invalid timestamp')
        screen.push(event['availableAt'], event['side'])
    last = screen.snapshot()
    return {k:last[k] for k in ('pointCount','games','points','setScores','status')}


def compare(events, dense, labels):
    truth = [r for r in labels if r.get('kind') == 'point' and r.get('side') in ('near','far')
             and r.get('confidence') in ('high','medium')]
    if not truth:
        raise ValueError('expected reviewed winners')
    pairs = _pair(truth, [r['t'] for r in events], offset=0, tolerance=2)
    joint = [(truth[i]['side'], events[j]['side']) for i,j in pairs]
    conditional = []
    for row in truth:
        sample = min(dense,key=lambda r:abs(row['t']-r['estimateAt']),default=None)
        p = sample['nearProbability'] if sample and abs(row['t']-sample['estimateAt']) <= .101 else None
        side = None if p is None or p == .5 else ('near' if p>.5 else 'far')
        conditional.append((row['side'], side))

    def counts(items):
        known = [(a,b) for a,b in items if b is not None]
        return dict(matched=len(items), answered=len(known), correct=sum(a==b for a,b in known),
                    alwaysNear=sum(a=='near' for a,_ in known), alwaysFar=sum(a=='far' for a,_ in known))

    return dict(known=len(truth), automatic=counts(joint), timeGiven=counts(conditional))


def review(args):
    events = forecast(args.events, args.events_sha)
    dense = forecast(args.dense, args.dense_sha)
    result = dict(eventsSha256=args.events_sha, denseSha256=args.dense_sha, proposals=len(events),
                  abstained=sum(e['side'] is None for e in events), dense=len(dense),
                  fixedEnds=simulate(events, change_ends=False),
                  standardSwitches=simulate(events, change_ends=True),
                  scoreEligible=False, promoted=False)
    result['visual'] = compare(events, dense, json.loads(args.labels.read_text()))
    if args.changes:
        import numpy as np
        from benchmark.plai_review.coverage import decode
        changes, _ = decode(np.load(args.changes, allow_pickle=False), 2781.503033)
        times = [e['t'] for e in events]
        pairs = _pair(changes,times)
        known = [(changes[i]['team'], events[j]['side']) for i,j in pairs if events[j]['side'] is not None]
        top = sum((team == 0) == (side == 'near') for team,side in known)
        result['graphicDiagnostic'] = dict(changes=len(changes), matched=len(pairs), answered=len(known),
                                           nearTop=top, nearBottom=len(known)-top,
                                           control=_control(changes,times,2781.503033,len(pairs)))
    save(result, args.report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('events','dense','labels','report'):
        parser.add_argument(field,type=Path)
    parser.add_argument('--changes',type=Path)
    parser.add_argument('--events-sha',required=True)
    parser.add_argument('--dense-sha',required=True)
    review(parser.parse_args())
