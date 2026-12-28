"""Post-run only. Compare frozen event files against a separate visual review.

All metrics are counts. No unmatched prediction is treated as a negative
outside the reviewed events. Server means physical half, not player identity.
"""
import argparse
import json
import math
from pathlib import Path

from benchmark.plai_review.referee import _pair
from .plai_from_video import digest
from .plai_terminal_review import checked


def match(labels, rows, key, tolerance):
    ticks = [r[key] for r in rows]
    if any(not math.isfinite(t) or t < 0 for t in ticks) or any(
            a >= b for a, b in zip(ticks, ticks[1:])):
        raise ValueError('Expected an ordered, unique forecast')
    return dict(_pair(labels, ticks, offset=0, tolerance=tolerance))


def compare(labels, events, scans):
    truth = sorted([r for r in labels if r['kind'] in ('point', 'first_fault', 'feed')
                    and r['confidence'] in ('medium', 'high')], key=lambda r: r['t'])
    if any(r['kind'] == 'point' and r['side'] not in ('near', 'far') for r in truth):
        raise ValueError('Expected winner half for reviewed points')
    assigned = match(truth, events, 't', 2)
    result = {}
    for kind in ('point', 'first_fault', 'feed'):
        indices = [i for i, r in enumerate(truth) if r['kind'] == kind]
        found = [i for i in indices if i in assigned]
        item = dict(reviewed=len(indices), matched=len(found))
        if kind == 'point':
            item['correct'] = sum(events[assigned[i]]['side'] == truth[i]['side'] for i in found)
        result[kind] = item

    serves = sorted([dict(t=r['serve_t'], side=r['server']) for r in labels
                     if r.get('serve_t') is not None and r.get('server') in ('near', 'far')],
                    key=lambda r: r['t'])
    if serves:
        proposals = [dict(t=s['launch']['t'], side=s['half']) for s in scans if s['server']]
        paired = match(serves, proposals, 't', 1)
        result['serve'] = dict(reviewed=len(serves), matched=len(paired),
                               correctHalf=sum(serves[i]['side'] == proposals[j]['side']
                                               for i, j in paired.items()))
    return result


def agreement(groups, paths):
    """Can the timestamp convention align the visual reference itself?"""
    points = sorted([r for group in groups.values() for r in group
                     if r['kind'] == 'point' and r['confidence'] in ('medium', 'high')],
                    key=lambda r: r['t'])

    def count(rows):
        counts = []
        for path in paths:
            links = _pair([dict(t=t) for t, _ in path], [e['t'] for e in rows])
            same = sum(path[i][1] == int(rows[j]['side'] == 'far') for i, j in links)
            counts.append((len(links), same, len(links)-same))
        keys = ['time', 'blackWhiteTop', 'greenBlueTop']
        return dict(reviewed=len(rows), matches={key: [min(v), max(v)]
                                                 for key, v in zip(keys, zip(*counts))})

    return dict(visual=count(points), high=count([r for r in points if r['confidence'] == 'high']))


def reference(video, groups):
    from benchmark.plai_review import audit, coverage, pairs, point_audit, referee
    if audit.sha(video) != referee.PINS[referee.TEST][0]:
        raise ValueError('Wrong post-run reference video')
    frames = audit.crops(video, audit.DURATION)
    if len(frames) != round(audit.DURATION*audit.HZ):
        raise ValueError('Incomplete post-run evaluation')
    cells, raw = coverage._cells(frames)
    states = [point_audit._state([tuple(col) for col in row]) for row in cells]
    _, paths = pairs._alternatives(states, coverage._finish(states, raw))
    return agreement(groups, paths)


def run(source, summary_sha, labels, video=None):
    summary = source/'summary.json'
    if digest(summary) != summary_sha:
        raise ValueError('Changed summary')
    info = json.loads(summary.read_text())
    if (info.get('schema') != 'plai-play-v1' or info.get('audioUsed') is not False
            or info.get('scoreEligible') is not False or info.get('physicalCapture') is not False):
        raise ValueError('Expected silent provisional end-view ledger')
    events = checked(source/'events.jsonl', info['outputs']['events.jsonl'])
    scans = checked(source/'serves.jsonl', info['outputs']['serves.jsonl'])
    groups = json.loads(labels.read_text())
    report = dict(summarySha256=summary_sha, labelsSha256=digest(labels),
                  groups={k: compare(rows, events, scans) for k, rows in groups.items()})
    if video is not None:
        report['agreement'] = reference(video, groups)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('summary_sha')
    parser.add_argument('labels', type=Path)
    parser.add_argument('--video', type=Path, help='Optional post-run display agreement only')
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False, indent=2))
