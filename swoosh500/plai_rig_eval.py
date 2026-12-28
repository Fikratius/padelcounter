"""Post-run comparison of a frozen provisional event stream with visual reviews.

Run separately from inference. Inputs are EVENTS.jsonl SHA256 WHOLE.json.
Reference windows must be continuous and exhaustively reviewed, including
uncertain attempts. Sparse lists of selected successes are not a reference.
A hash binds the forecast bytes, not their creation time or source provenance.
No path, row, point label, per-point timestamp or tuned offset is exported.
"""
import argparse
from bisect import bisect_left, bisect_right
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

TARGET = 10
TOLERANCE = 2.0
SIDES = ('near', 'far')
NON_POINTS = ('feed', 'first_fault', 'let')
# Pins identify the archived reviews, not verified officiating decisions.
WHOLE_219 = '6e1e400fb8e8136dbedec39e1e7741233f30f7929de8735fb264a314091931d9'
LABELS_079 = 'a48927b312babd0342d7def045590daccb2c154440deedf59bb76fa1184da533'
INTAKE_079 = 'dbfd05ff12368269dbc2370a7582f60a7830e617d6df79d3daf1fecd83995da7'


def _number(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def _validate(events):
    last = issued = -1
    for e in events:
        if (not isinstance(e, dict) or not _number(e.get('t'))
                or not _number(e.get('availableAt')) or e.get('scoreEligible') is not False
                or 'side' not in e or e['side'] not in (*SIDES, None)
                or e.get('manual') or not last < e['t'] <= e['availableAt']
                or e['availableAt'] < issued):
            raise ValueError('Expected chronological provisional calls in source seconds')
        last, issued = e['t'], e['availableAt']


def _checked(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError('Digest mismatch')
    return data


def _sealed(path, expected):
    rows = [json.loads(line) for line in _checked(path, expected).splitlines()]
    _validate(rows)
    return rows


def _unique_links(labels, events, tolerance):
    """No winner-based alignment. Reject duplicate or ambiguous timing windows."""
    ts = [e['t'] for e in events]
    anchors = [r['t'] for r in labels]
    links = {}
    for i, t in enumerate(anchors):
        lo = bisect_left(ts, t-tolerance)
        if bisect_right(ts, t+tolerance) != lo+1:
            continue
        when = ts[lo]
        if bisect_right(anchors, when+tolerance)-bisect_left(anchors, when-tolerance) == 1:
            links[i] = lo
    return links


def _runs(indices):
    """A missing ordinal or a gap in call indices breaks continuity."""
    prefix = longest = run = 0
    previous = None
    for i, j in enumerate(indices):
        if j is None:
            run = 0
        else:
            run = run+1 if previous is not None and j == previous+1 else 1
            longest = max(longest, run)
            if i == prefix == j:
                prefix += 1
        previous = j
    return prefix, longest


def assess(events, window, *, high_only=False):
    """Compare one window without bridging any unresolved or omitted event."""
    _validate(events)
    if not isinstance(window, dict) or not isinstance(window.get('labels'), list):
        raise ValueError('Expected a continuous review window')
    bounds = window.get('bounds')
    if (not isinstance(bounds, list) or len(bounds) != 2
            or not all(map(_number, bounds)) or not bounds[0] < bounds[1]):
        raise ValueError('Invalid review bounds')
    start, end = bounds
    rows = window['labels']
    previous = -1
    for r in rows:
        if (not isinstance(r, dict) or not _number(r.get('t')) or not previous < r['t']
                or not start <= r['t'] < end or r.get('confidence') not in ('high', 'medium', 'low')
                or r.get('kind') not in ('point', 'unclear', 'uncertain', *NON_POINTS)
                or 'side' not in r or r['side'] not in (*SIDES, None)
                or (r['kind'] != 'point' and r['side'] is not None)):
            raise ValueError('Invalid, disordered or out-of-window review')
        previous = r['t']
    calls = [e for e in events if start <= e['t'] < end]
    links = _unique_links(rows, calls, TOLERANCE)
    indices = []
    known = timed = wrong = abstained = unknown = run = ceiling = 0
    for i, r in enumerate(rows):
        # Low confidence in an apparent fault or feed also breaks a run.
        if r['confidence'] != 'low' and r['kind'] in NON_POINTS:
            continue
        if (r['kind'] != 'point' or r['side'] is None or r['confidence'] == 'low'
                or (high_only and r['confidence'] != 'high')):
            indices.append(None)
            unknown += 1
            run = 0
            continue
        known += 1
        run += 1
        ceiling = max(ceiling, run)
        j = links.get(i)
        if j is not None:
            timed += 1
            side = calls[j]['side']
            abstained += side is None
            wrong += side is not None and side != r['side']
            if side != r['side']:
                j = None
        indices.append(j)
    prefix, longest = _runs(indices)
    delay = [e['availableAt']-e['t'] for e in calls]
    return dict(calls=len(calls), known=known, unresolvedBarriers=unknown, timed=timed,
                missedOrAmbiguous=known-timed, correct=timed-wrong-abstained,
                wrong=wrong, abstentions=abstained, callsWithoutUniqueKnownPoint=len(calls)-timed,
                timedWinnerPrefix=prefix, longestTimedRun=longest, referenceCeiling=ceiling,
                tenConsecutive=longest >= TARGET, toleranceSeconds=TOLERANCE,
                medianDelaySeconds=round(median(delay), 6) if delay else None,
                maxDelaySeconds=round(max(delay), 6) if delay else None)


def _review079(labels, intake):
    """Never concatenate the three noncontiguous minute-long clips."""
    if (intake['videoSha256'] != labels['silentSourceSha256']
            or labels['source'] != intake['source'] or labels['trainingUsed'] is not False
            or labels['audioUsed'] is not False or labels['masked'] is not True):
        raise ValueError('Wrong held-out review or source')
    windows = []
    for clip in intake['clips']:
        lo, hi = clip['start'], clip['start']+60
        rows = [r for r in labels['events'] if lo <= r['t'] < hi]
        windows.append(dict(bounds=[lo, hi], labels=rows))
    if sum(len(w['labels']) for w in windows) != len(labels['events']):
        raise ValueError('Review and clip bounds disagree')
    return windows


def evaluate(events, digest, reference, *, intake=None, video=None):
    calls = _sealed(events, digest)  # Must succeed before any review is opened.
    if intake is None:
        pin = WHOLE_219
        review = json.loads(_checked(reference, pin))
        windows = [review['all']]
    else:
        if video is not None:
            raise ValueError('The optional graphic audit is limited to 219')
        pin = LABELS_079
        windows = _review079(json.loads(_checked(reference, pin)),
                             json.loads(_checked(intake, INTAKE_079)))
    reports = [assess(calls, w) for w in windows]
    result = dict(schema='plai-rig-eval-v1', forecastSha256=digest, referenceSha256=pin,
                  review='079-clips' if intake else '219-whole', target=TARGET,
                  calls=len(calls), outsideReview=len(calls)-sum(r['calls'] for r in reports),
                  windows=reports, highOnly=[assess(calls, w, high_only=True) for w in windows],
                  referenceCeiling=max(r['referenceCeiling'] for r in reports),
                  longestTimedRun=max(r['longestTimedRun'] for r in reports),
                  tenConsecutive=any(r['tenConsecutive'] for r in reports),
                  referenceVerified=False, scoreEligible=False, scoreCertified=False)
    if video is not None:
        result['conditionalGraphic'] = _graphic(video, calls)
    _checked(events, digest)
    return result


def _graphic_runs(calls, paths):
    """Same forecast indices at the same ordinals on every conditional path.

    Only this diagnostic uses the historical graphic convention (2 s display
    lag, 3 s tolerance). Exclude the inferred final step. No tuning, averaging,
    selecting the most agreeable path or choosing a row assignment.
    """
    if not paths or len({len(path) for path in paths}) != 1:
        raise ValueError('Expected complete equal-length alternatives')
    alternatives = []
    for path in paths:
        anchors = [dict(t=t-2) for t, _ in path]
        links = _unique_links(anchors, calls, 3)
        alternatives.append(links)
    result = dict(paths=len(paths), lagSeconds=2, toleranceSeconds=3,
                  inferredFinalStepExcluded=True, fixedEndsAssumed=True,
                  rowMappingVerified=False, certified=False)
    for near_row, key in enumerate(('nearTop', 'nearBottom')):
        agreed = []
        for i in range(len(paths[0])-1):
            links = {links.get(i) for links in alternatives}
            winners = {p[i][1] for p in paths}
            j = next(iter(links)) if len(links) == 1 else None
            if j is not None and (len(winners) != 1 or
                                  calls[j]['side'] != SIDES[next(iter(winners)) ^ near_row]):
                j = None
            agreed.append(j)
        prefix, longest = _runs(agreed)
        result[key] = dict(commonCorrect=sum(j is not None for j in agreed),
                           commonTimedPrefix=prefix, commonLongestTimedRun=longest)
    return result


def _graphic(video, calls):
    # The pinned original is needed. The public aggregates contain no paths.
    from benchmark.plai_review import audit, coverage, pairs, point_audit, referee
    pin = referee.PINS[referee.TEST][0]
    if audit.sha(video) != pin:
        raise ValueError('Expected the pinned 219 video for the graphic comparison')
    frames = audit.crops(video, audit.DURATION)
    if len(frames) != round(audit.DURATION*audit.HZ):
        raise ValueError('Incomplete graphic review')
    cells, raw = coverage._cells(frames)
    states = [point_audit._state([tuple(col) for col in row]) for row in cells]
    _, paths = pairs._alternatives(states, coverage._finish(states, raw))
    if len(paths) != 9 or len(paths[0]) != 134 or audit.sha(video) != pin:
        raise ValueError('Could not reproduce all nine archived conditional paths')
    return _graphic_runs(calls, paths)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events', type=Path)
    parser.add_argument('digest', help='SHA-256 of provisional events, captured before review')
    parser.add_argument('reference', type=Path, help='219 whole.json or 079 labels.json')
    parser.add_argument('--intake', type=Path, help='079 intake.json with original clip bounds')
    parser.add_argument('--video', type=Path, help='optional separate conditional 219 graphic audit')
    print(json.dumps(evaluate(**vars(parser.parse_args())), allow_nan=False, indent=2))
