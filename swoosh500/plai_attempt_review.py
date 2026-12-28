"""Post-run visual review of sealed service and point forecasts.

Reviewers mark all visible takeoffs inside each interval. An unidentified
outcome can still have an identifiable server. Examples of feeds are not a
complete inventory, so don't use them as all the negatives in a match.
"""
import argparse
import json
import math
from pathlib import Path

from .plai_formation import COLORS
from .plai_from_video import digest
from .plai_play_review import compare, match
from .plai_terminal_review import checked


def assess(window, events, scans):
    lo, hi = window['bounds']
    labels = window['labels']
    if not 0 <= lo < hi or not math.isfinite(hi):
        raise ValueError('Invalid review interval')
    starts = []
    for r in labels:
        if not lo <= r['t'] < hi:
            raise ValueError('Out-of-window event')
        t = r.get('serve_t')
        if t is None:
            continue
        if (not lo <= t <= r['t'] or r['kind'] == 'feed' or r['server'] not in ('near', 'far')
                or r['shirt'] not in (*COLORS, None) or r['imageSide'] not in ('left', 'right', None)):
            raise ValueError('Invalid service label')
        starts.append(dict(r, t=t))
    starts.sort(key=lambda r: r['t'])
    if any(a['t'] == b['t'] for a, b in zip(starts, starts[1:])):
        raise ValueError('Repeated service label')

    launches = [dict(r, t=r['launch']['t']) for r in scans if r['server']
                and lo <= r['launch']['t'] < hi]
    calls = [e for e in events if lo <= e['t'] < hi]
    links = match(starts, launches, 't', 1)
    report = compare(labels, calls, launches)
    counts = dict(reviewed=len(starts), proposals=len(launches), matched=len(links),
                  unpaired=len(launches)-len(links))
    for label, field in [('server', 'half'), ('shirt', 'server'), ('imageSide', 'imageSide')]:
        known = [i for i, row in enumerate(starts) if row[label] is not None]
        counts[field] = dict(known=len(known), correct=sum(
            i in links and launches[links[i]][field] == starts[i][label] for i in known))
    counts['joint'] = sum(all(starts[i][label] is not None
                              and launches[j][field] == starts[i][label]
                              for label, field in [('server', 'half'), ('shirt', 'server'),
                                                   ('imageSide', 'imageSide')])
                          for i, j in links.items())
    report['serve'] = counts
    report['calls'] = len(calls)
    report['lowConfidence'] = sum(r['confidence'] == 'low' for r in labels)
    return report


def run(source, summary_sha, windows):
    summary = source/'summary.json'
    if digest(summary) != summary_sha:
        raise ValueError('Changed summary')
    info = json.loads(summary.read_text())
    if (info.get('schema') != 'plai-play-v1' or info.get('role') != 'end_view_only'
            or any(info.get(k) is not False for k in ('audioUsed', 'scoreEligible',
                                                      'scoreCertified', 'physicalCapture'))):
        raise ValueError('Expected a provisional silent end-view ledger')
    events = checked(source/'events.jsonl', info['outputs']['events.jsonl'])
    scans = checked(source/'serves.jsonl', info['outputs']['serves.jsonl'])
    groups = json.loads(windows.read_text())
    intervals = sorted(w['bounds'] for w in groups.values())
    if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
        raise ValueError('Overlapping review intervals')
    return dict(summarySha256=summary_sha, windowsSha256=digest(windows),
                groups={k: assess(w, events, scans) for k, w in groups.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('summary_sha')
    p.add_argument('windows', type=Path)
    print(json.dumps(run(**vars(p.parse_args())), indent=2, allow_nan=False))
