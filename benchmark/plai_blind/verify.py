"""Post-run evaluation only. Never import a reference while making a forecast.

Record the forecast SHA-256 separately before opening the independent journal.
The digest binds the bytes, not when a reviewer first saw them. A verified
reference attests to stable team IDs, match format, and independent observation
on the same original video clock. An incomplete reference may start mid-game.
This evaluator never certifies hardware, contact events or data provenance.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re

from swoosh500.scoreboard_rules import advance


def _number(x):
    return (type(x) is int and x.bit_length() <= 53) or (type(x) is float and math.isfinite(x))


def _rules(rules):
    if (not isinstance(rules, dict) or set(rules) != {'format', 'setsToWin'}
            or rules['format'] not in ('golden', 'advantage')
            or type(rules['setsToWin']) is not int or rules['setsToWin'] not in (1, 2, 3)):
        raise ValueError('expected golden or advantage, final set played, tie-break at 6-6')


def score_progress(points, rules):
    """Project stable-team point decisions from zero. Never jump over an unknown."""
    _rules(rules)
    state = ((0, 0), (0, 0), ('0', '0'))
    history, count, blocked = [], 0, None
    for i, point in enumerate(points):
        if max(state[0]) == rules['setsToWin']:
            blocked = dict(index=i, reason='after_match_end')
            break
        team = point['team']
        if team is None:
            blocked = dict(index=i, reason='abstention')
            break
        if type(team) is not int or team not in (0, 1):
            raise ValueError('expected a stable team ID')
        before = state
        state = advance(state, team, golden=rules['format'] == 'golden')
        if state[0] != before[0]:
            final = list(before[1])
            final[team] += 1
            history.append(final)
        count += 1
    return dict(pointCount=count, sets=list(state[0]), setScores=history,
                games=list(state[1]), points=list(state[2]), blockedBy=blocked,
                finished=max(state[0]) == rules['setsToWin'] and blocked is None)


def _validate(doc, kind):
    if not isinstance(doc, dict) or doc.get('schema') != f'plai-blind-{kind}-v1':
        raise ValueError('unexpected ' + kind + ' schema')
    _rules(doc.get('rules'))
    digest, duration, points = doc.get('videoSha256'), doc.get('duration'), doc.get('points')
    if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
        raise ValueError('missing or invalid source SHA-256')
    if (not _number(duration) or duration <= 0 or not isinstance(points, list)
            or type(doc.get('complete')) is not bool):
        raise ValueError('invalid duration, point journal or completeness flag')
    previous = -1
    for point in points:
        if not isinstance(point, dict) or 'team' not in point:
            raise ValueError('expected timestamp and team')
        t, team = point.get('t'), point['team']
        if not _number(t) or not 0 <= t <= duration or t <= previous:
            raise ValueError('unordered, duplicate or out-of-range event')
        if not (kind == 'prediction' and team is None):
            if type(team) is not int or team not in (0, 1):
                raise ValueError('invalid stable team ID')
        previous = t


def _align(ref, pred, tolerance):
    """One-to-one, chronological, most matches then least absolute time error.

    Same objective as benchmark/match-benchmark.js. No winner labels or scores
    enter the alignment. Retain unmatched items in chronological order.
    """
    n, m = len(ref), len(pred)
    if (n + 1) * (m + 1) > 4_000_000:
        raise ValueError('point journals too large for the bounded comparison')
    back = [bytearray(m + 1) for _ in range(n + 1)]
    prev = [(0, 0.)] * (m + 1)
    for i, a in enumerate(ref, 1):
        row = [(0, 0.)]
        for j, b in enumerate(pred, 1):
            delta = abs(a['t'] - b['t'])
            best, step = (prev[j], 1) if prev[j] >= row[-1] else (row[-1], 2)
            if delta <= tolerance:
                k, cost = prev[j - 1]
                if (k + 1, cost - delta) >= best:
                    best, step = (k + 1, cost - delta), 3
            back[i][j] = step
            row.append(best)
        prev = row
    i, j, pairs = n, m, []
    while i and j:
        step = back[i][j]
        if step == 3:
            pairs.append((i - 1, j - 1))
        i -= step != 2
        j -= step != 1
    i = j = 0
    for a, b in [*reversed(pairs), (n, m)]:
        while i < a or j < b:
            if j == b or (i < a and ref[i]['t'] < pred[j]['t']):
                yield i, None
                i += 1
            else:
                yield None, j
                j += 1
        if a < n:
            yield a, b
            i, j = a + 1, b + 1


def _compare(pred, ref, tolerance):
    if not _number(tolerance) or tolerance < 0:
        raise ValueError('invalid time tolerance')
    for key in ('videoSha256', 'rules', 'duration'):
        if ref[key] != pred[key]:
            raise ValueError('journal mismatch: ' + key)
    reference, forecast = ref['points'], pred['points']
    rules = ref['rules']
    ref_score = score_progress(reference, rules) if ref['complete'] and ref.get('zeroStart', True) is True else None
    pred_score = score_progress(forecast, rules) if pred['complete'] and pred.get('zeroStart', True) is True else None
    blockers = []
    for doc, required in ((ref, ('independent', 'verified', 'complete')),
                          (pred, ('realVideo', 'heldOut', 'continuous', 'complete', 'overlayMasked'))):
        for key in required:
            if doc.get(key) is not True:
                blockers.append(('reference.' if doc is ref else 'prediction.') + key)
    for doc in (ref, pred):
        if (doc.get('coordinateSystem', 'stable-team') != 'stable-team'
                or doc.get('zeroStart', True) is not True
                or doc.get('teamMappingVerified', True) is not True
                or doc.get('sourceIdentityVerified', True) is not True):
            blockers.append('unverified_team_source_or_start')
    if pred.get('clockId') != ref.get('clockId'):
        raise ValueError('journal mismatch: clockId')
    if pred.get('manual') is not False or any(p.get('manual') for p in forecast):
        blockers.append('manual_or_unspecified')
    if (pred.get('synthetic') is not False or ref.get('synthetic') is not False
            or any(p.get('synthetic') for p in reference + forecast)):
        blockers.append('synthetic_or_unspecified')
    if ref.get('gaps') or ref.get('review') or not (ref_score and ref_score['finished']):
        blockers.append('reference_not_whole_match')
    if pred.get('gaps') or pred.get('blockedBy') or pred.get('stale'):
        blockers.append('prediction_gap_or_stoppage')

    rows, prefix, first = [], 0, None
    known_full = bool(ref_score and ref_score['finished'] and ref.get('verified') is True
                      and ref.get('independent') is True and not ref.get('gaps')
                      and not ref.get('review') and 'unverified_team_source_or_start' not in blockers)
    counts = dict(reference=len(reference), predicted=len(forecast), correct=0,
                  wrong=0, missed=0, abstained=0, unmatchedPredictions=0)
    for i, j in _align(reference, forecast, tolerance):
        a = reference[i] if i is not None else {}
        b = forecast[j] if j is not None else {}
        if i is None:
            kind = 'unmatchedPredictions'
        elif j is None:
            kind = 'missed'
        elif b['team'] is None:
            kind = 'abstained'
        else:
            kind = 'correct' if a['team'] == b['team'] else 'wrong'
        counts[kind] += 1
        status = kind
        if i is None:
            status = 'extra' if known_full else 'unlabelled'
        row = dict(status=status, referenceIndex=i, predictionIndex=j, t=a.get('t', b.get('t')),
                   referenceTeam=a.get('team'), predictedTeam=b.get('team'), predictedAt=b.get('t'))
        rows.append(row)
        if first is None:
            if kind == 'correct':
                prefix += 1
            else:
                first = row
    counts['extra'] = counts['unmatchedPredictions'] if known_full else None
    exact = bool(not blockers and first is None and pred_score and pred_score['finished']
                 and pred_score['setScores'] == ref_score['setScores'])
    if (pred.get('scoreEligible') is not True or pred.get('estimated')
            or pred.get('productionEligible', True) is not True
            or any(p.get('estimated') or p.get('scoreEligible') is False for p in forecast)):
        blockers.append('experimental_or_unapproved')
    return dict(schema='plai-blind-audit-v1', videoSha256=ref['videoSha256'],
                toleranceSeconds=tolerance, counts=counts, firstMismatch=first,
                correctScorePrefix=prefix if known_full and pred['complete'] else None,
                referenceScore=ref_score, predictedScore=pred_score,
                blindMatchExact=exact, fullMatchPass=exact and not blockers,
                scoreCertified=False, blockers=blockers, rows=rows)


def verify(forecast_path, reference_path, expected_sha256, tolerance=0.75):
    """Load the reference only after checking a separately recorded forecast hash."""
    raw = Path(forecast_path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError('forecast SHA-256 mismatch')
    pred = json.loads(raw)
    _validate(pred, 'prediction')
    source = Path(reference_path).read_bytes()
    ref = json.loads(source)
    _validate(ref, 'reference')
    report = _compare(pred, ref, tolerance)
    report.update(predictionSha256=digest, referenceSha256=hashlib.sha256(source).hexdigest())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('forecast', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--sha256', required=True, help='forecast hash recorded before review')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--tolerance', default=.75, type=float, help='seconds')
    opt = parser.parse_args()
    result = verify(opt.forecast, opt.reference, opt.sha256, opt.tolerance)
    with os.fdopen(os.open(opt.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps({k: result[k] for k in ('counts', 'correctScorePrefix', 'blindMatchExact',
                                            'fullMatchPass', 'blockers')}))


if __name__ == '__main__':
    main()
