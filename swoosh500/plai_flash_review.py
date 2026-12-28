"""Separate evaluation step. Never supply reviewed times to the tracker.

Measure visible ball centres, then one-to-one matches on visually reviewed
bounces. An unlabelled transition is never counted as correct or incorrect.
"""
import argparse
import json
import math
from pathlib import Path

from .plai_terminal_review import checked, locations


def impacts(events, pixels, labels):
    frames = {p['frame']: p for p in pixels}
    if (len(frames) != len(pixels) or any(r.get('provenance')!='source_floor_candidate'
            or r.get('scoreEligible') is not False for r in events)
            or any(x['frame']>=y['frame'] for x,y in zip(events,events[1:]))):
        raise ValueError('Expected unique provisional detections')
    if len({r['frame'] for r in labels}) != len(labels):
        raise ValueError('Duplicate reviewed bounce')
    # Reviewed frames separated by <=4 frames would require full alignment.
    labels = sorted(labels,key=lambda r:r['frame'])
    if any(b['frame']-a['frame']<=4 for a,b in zip(labels,labels[1:])):
        raise ValueError('Overlapping evaluation regions')
    results = []
    for r in labels:
        if r['x'] is None or r['y'] is None:
            continue
        def distance(p):
            return math.hypot(p['x']-r['x'],p['y']-r['y'])
        candidate = min((p for p in events if abs(p['frame']-r['frame'])<=2
                        and distance(p)<=8),default=None,key=distance)
        centre = frames.get(r['frame'])
        results.append(dict(frame=r['frame'],role=r['role'],confidence=r['confidence'],
                            side=r['side'], tracked=centre is not None and distance(centre)<=5,
                            detected=candidate is not None,
                            correctHalf=candidate is not None and candidate['bounceSide']==r['side']))
    def report(rows):
        return dict(visible=len(rows), **{k:sum(p[k] for p in rows)
                    for k in ('tracked','detected','correctHalf')})
    high = [r for r in results if r['confidence']=='high']
    last = [r for r in high if r['role'] in ('first','second')]
    return dict(visible=report(results), high=report(high), lastStroke=report(last),
                second=report([r for r in last if r['role']=='second']), details=results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ['track','track_sha','bounces','bounce_sha','centres','labels']:
        p.add_argument(k,type=str if k.endswith('_sha') else Path)
    args = p.parse_args()
    pixels = checked(args.track,args.track_sha)
    events = checked(args.bounces,args.bounce_sha)
    fixed = json.loads(args.centres.read_text())
    if len(fixed)%5:
        raise ValueError('Expected groups of five fixed-offset centres')
    print(json.dumps(dict(centres=locations(pixels,fixed), final=locations(pixels,fixed[4::5]),
          bounces=impacts(events,pixels,json.loads(args.labels.read_text()))),indent=2))
