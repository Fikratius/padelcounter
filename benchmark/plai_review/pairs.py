"""Aggregate-only retrospective evaluation of sealed PLAI 219 pair ledgers.

Never import from an inference module. Legal scoreboard paths are constructed
without access to candidate decisions. The graphic can lag, be corrected or
omit steps. Neither row assignment is selected, even when one fits better.
"""
import argparse
from itertools import groupby
import json
import math
from pathlib import Path

from . import audit, coverage, journal, point_audit as point, referee


def _alternatives(states, graphic):
    """Enumerate complete maximum-length paths, bounded by the journal policy."""
    original = journal._aggregate(states, graphic, [])
    if not (original.get('reachesLastDisplay') and original.get('conditionalFinalStep')
            and original['allPathsCompared']):
        raise ValueError('No bounded complete set of conditional display paths')
    runs = []
    cursor = 0
    for state, group in groupby(states):
        n = sum(1 for _ in group)
        if n >= 3 and state is not None:
            value = state if state[2] is not None else (*state[:2], ('0', '0'))
            runs.append((cursor, cursor+n, value))
        cursor += n

    # Use a reverse traversal from the last stable state. This is an
    # independent enumeration, cross-checked against journal._aggregate.
    prior, games, points = runs[-1][2]
    final, = [k for k in (0, 1) if prior[k] == 6 and
              point.advance(((0, 0), games, points), k, golden=True)[0][k]]
    edges = [[] for _ in runs]
    depths = [0] + [-1]*(len(runs)-1)
    for j, (_, _, after) in enumerate(runs):
        for i in range(j):
            if depths[i] < 0:
                continue
            row = point._winner(runs[i][2], after)
            if row is not None:
                edges[j].append((i, row))
                depths[j] = max(depths[j], depths[i]+1)

    stack = [(len(runs)-1, [(runs[-1][1]/audit.HZ, final)])]
    paths = []
    while stack:
        j, tail = stack.pop()
        if j == 0:
            paths.append(tail)
            if len(paths) > journal.MAX_ENUMERATED:
                raise ValueError('Ambiguous journal above path cap')
            continue
        for i, row in edges[j]:
            if depths[i] == depths[j]-1:
                stack.append((i, [(runs[j][0]/audit.HZ, row)] + tail))
    if (len(paths) != original['optimalPaths']
            or any(len(p) != original['conditionalPoints'] for p in paths)
            or sum(len(set(level)) == 1 for level in zip(*paths)) != original['unanimousEvents']):
        raise ValueError('Disagreement between independent enumerations')
    return original, paths


def _validate(rows):
    t = at = -1
    for i, r in enumerate(rows, 1):
        p = r['pair']
        if (r.get('scoreEligible') is not False or r['seq'] != i
                or (p is not None and (type(p) is not int or p not in (0, 1)))
                or not t < r['t'] <= r['availableAt'] or r['t'] < 0
                or not at < r['availableAt'] <= audit.DURATION+.1
                or not math.isfinite(r['t']) or not math.isfinite(r['availableAt'])):
            raise ValueError('Invalid provisional pair sequence')
        t, at = r['t'], r['availableAt']


def _prefix(values):
    return next((i for i, same in enumerate(values) if not same), len(values))


def _count(rows, path, first_row):
    # Alignment uses timestamps only. A 2 s display lag and 3 s tolerance
    # are the existing retrospective referee convention. Ordinal metrics
    # below do not realign after a missed or additional proposal.
    pairs = referee._pair([dict(t=t) for t, _ in path], [r['t'] for r in rows])
    winner = [r['pair'] for r in rows]
    target = [row ^ first_row for _, row in path]
    correct = [(i, j) for i, j in pairs if target[i] == winner[j]]
    same = [a == b for a, b in zip(target, winner)]
    common = set(correct)
    return dict(timeMatches=len(pairs), matchedCorrectPair=len(correct),
                matchedWrongOrUnknown=len(pairs)-len(correct),
                missing=len(path)-len(pairs), unpairedCalls=len(rows)-len(pairs),
                ordinalCorrect=sum(same), winnerPrefix=_prefix(same),
                timedWinnerPrefix=_prefix([(i, i) in common for i in range(len(path))]),
                exactSequence=int(len(path) == len(rows) == len(correct)))


def _report(rows, paths):
    _validate(rows)
    options = {}
    for top in (0, 1):
        counts = [_count(rows, path, top) for path in paths]
        options['blackWhiteTop' if top == 0 else 'greenBlueTop'] = {
            k: [min(c[k] for c in counts), max(c[k] for c in counts)] for k in counts[0]}
    return dict(calls=len(rows), unassigned=sum(r['pair'] is None for r in rows),
                allPathRanges=options)


def compare(video, sealed):
    if not sealed or len(sealed) > 12:
        raise ValueError('Supply between one and twelve pair ledgers')
    pinned = referee.PINS[referee.TEST][0]

    def read():
        if audit.sha(video) != pinned:
            raise ValueError('Expected the pinned PLAI 219 source')
        outputs = []
        for file, expected in sealed:
            if audit.sha(file) != expected:
                raise ValueError('Forecast digest mismatch')
            rows = list(map(json.loads, file.read_text().splitlines()))
            _validate(rows)
            outputs.append(rows)
        return outputs

    ledgers = read()
    frames = audit.crops(video, audit.DURATION)
    if len(frames) != round(audit.DURATION*audit.HZ):
        raise ValueError('Incomplete post-run evaluation')
    cells, raw = coverage._cells(frames)
    states = [point._state([tuple(col) for col in row]) for row in cells]
    metrics, paths = _alternatives(states, coverage._finish(states, raw))
    reports = [dict(sha256=h, **_report(rows, paths)) for (_, h), rows in zip(sealed, ledgers)]
    if read() != ledgers:
        raise ValueError('Changed inputs')
    return dict(metrics, schema='plai-pair-audit-v1', reports=reports,
                assumedLagSeconds=2, toleranceSeconds=3,
                sourceSha256=pinned, audioUsed=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video', type=Path)
    p.add_argument('--ledger', nargs=2, action='append', required=True, metavar=('PATH', 'SHA256'))
    args = p.parse_args()
    print(json.dumps(compare(args.video, [(Path(f), h) for f, h in args.ledger]),
                     allow_nan=False, indent=2))
