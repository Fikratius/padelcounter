"""Conditional, offline score from side votes alone. No score or label reader.

Every window is assumed to represent exactly one point, including abstentions.
A cut breaks the binding between teams and ends. It cannot tell us how many
points a broadcast omitted. Never use this projection for official scoring.
"""
from math import isfinite

from swoosh500.scoreboard_rules import advance


ZERO = ((0, 0), (0, 0), ('0', '0'))
MAX_STATES = 8192


def _agree(values):
    it = iter(values)
    first = next(it, None)
    return first if all(x == first for x in it) else None


def _merge(states, key, history, first):
    # Finished set detail and choice of first serving team in this set don't
    # affect any subsequent point award. Keep only their unanimous values.
    if key in states:
        old, opener = states[key]
        history = tuple(a if a == b else None for a, b in zip(old, history, strict=True))
        if opener != first:
            first = None
    states[key] = (history, first)


def _step(states, side, reset, target, golden, *, change_ends=True):
    out, winners, discarded = {}, set(), 0
    for (before, near), (history, first) in states.items():
        if max(before[0]) == target:
            discarded += 1
            continue
        tie = before[1] == (6, 6)
        for mapping in ((0, 1) if reset else (near,)):
            teams = (0, 1) if side is None else (mapping ^ int(side == 'far'),)
            for team in teams:
                winners.add(team)
                after = advance(before, team, golden=golden)
                sets, opener = history, first
                if after[0] != before[0]:
                    final = list(before[1])
                    final[team] += 1
                    sets += (tuple(final),)
                    if opener is not None:
                        opener ^= sum(final) % 2
                # End of a tie-break changes sides exactly once even if the
                # final point also fell on a multiple of six.
                if tie:
                    flip = after[0] != before[0] or sum(map(int, after[2])) % 6 == 0
                else:
                    flip = before[1] != after[1] and sum(before[1]) % 2 == 0
                _merge(out, (after, mapping ^ int(change_ends and flip)), sets, opener)
                if len(out) > MAX_STATES:
                    return None, None, discarded
    return out, _agree(winners), discarded


def _server(score, first, target):
    # Relative to the first serving *team*, not a guessed individual server.
    if first is None or max(score[0]) == target:
        return None
    if score[1] == (6, 6):
        n = sum(map(int, score[2]))
        return first ^ (((n + 1) // 2) % 2)
    return first ^ (sum(score[1]) % 2)


def _view(states, target):
    scores = {s for s, _ in states}
    sets, games, points = (_agree(s[i] for s in scores) for i in range(3))
    completed = _agree(len(h) for h, _ in states.values())
    history = None if completed is None else [
        _agree(h[i] for h, _ in states.values()) for i in range(completed)]
    finished = _agree(max(s[0]) == target for s in scores)
    return dict(states=len(states), distinctScores=len(scores), agreed=len(scores) == 1,
                sets=list(sets) if sets is not None else None,
                games=list(games) if games is not None else None,
                points=list(points) if points is not None else None,
                setScores=None if history is None else [list(v) if v else None for v in history],
                nearTeam=_agree(n for _, n in states) if finished is False else None,
                nextServerRelativeToFirst=_agree(_server(s, first, target)
                                                 for (s, _), (_, first) in states.items()),
                finished=finished, finishedStates=sum(max(s[0]) == target for s, _ in states),
                matchWinner=_agree(s[0].index(target) if target in s[0] else None for s in scores))


def _clock(x):
    return type(x) in (float, int) and 0 <= x <= 2**53 and isfinite(x)


def build(points, rules, cuts=(), *, change_ends=True):
    """Merge equivalent states, not path counts. Unknown fields are JSON null.

    Team 0 starts near. Server 0 denotes the unknown initial serving pair,
    not necessarily team 0. Times are increasing seconds on the same clock.
    With change_ends=False, pairs stay on the same ends within each camera
    segment, even in tie-breaks. Service order and cut resets are unaffected.
    """
    if type(change_ends) is not bool:
        raise ValueError('expected a boolean change_ends')
    if (not isinstance(rules, dict) or rules.get('format') not in ('golden', 'advantage')
            or type(rules.get('setsToWin')) is not int or rules['setsToWin'] not in (1, 2, 3)):
        raise ValueError('expected golden or advantage and 1 to 3 sets to win')
    cuts = tuple(cuts)
    if not all(_clock(c) for c in cuts) or any(a >= b for a, b in zip(cuts, cuts[1:])):
        raise ValueError('invalid or unordered cuts')
    events, last = [], -1
    for p in points:
        if (not isinstance(p, dict) or not _clock(p.get('t')) or p['t'] <= last
                or 'side' not in p or p['side'] not in ('near', 'far', None)):
            raise ValueError('expected strictly increasing times and near, far or null')
        last = p['t']
        events.append((last, p['side']))

    target = rules['setsToWin']
    states = {(ZERO, 0): ((), 0)}
    timeline = []
    first = blocked = None
    cursor = discarded = 0
    peak = 1
    for index, (t, side) in enumerate(events):
        reset = cursor < len(cuts) and cuts[cursor] <= t
        while cursor < len(cuts) and cuts[cursor] <= t:
            cursor += 1
        states, winner, lost = _step(states, side, reset, target, rules['format'] == 'golden',
                                     change_ends=change_ends)
        discarded += lost
        if not states:
            blocked = dict(index=index, t=t, reason='state_limit' if states is None else 'after_match_end')
            break
        row = _view(states, target)
        row.update(index=index, t=t, side=side, winnerTeam=winner, cut=reset,
                   discardedEarlyEnds=lost)
        timeline.append(row)
        peak = max(peak, len(states))
        if first is None and not row['agreed']:
            first = dict(index=index, t=t)
    end = _view(states, target) if states else None
    if end is not None:
        # A cut after the last observed point invalidates only the future map.
        if cursor < len(cuts):
            end['nearTeam'] = None
        end['examples'] = [dict(sets=list(s[0]), games=list(s[1]), points=list(s[2]))
                           for s in sorted({s for s, _ in states})[:3]]
    return dict(schema='plai-conditional-score-v1', rules=dict(rules), estimated=True,
                scoreCertified=False, scoreEligible=False, complete=False,
                assumptions=dict(zeroStart=True, initialNearTeam=0, onePointPerWindow=True,
                                 noOmittedPoints=True, changeEnds=change_ends, verified=False),
                windows=len(events), abstentions=sum(s is None for _, s in events),
                uniquePrefix=first['index'] if first else len(timeline), firstAmbiguous=first,
                discardedEarlyEnds=discarded, peakStates=peak, blockedBy=blocked,
                cuts=len(cuts), timeline=timeline, end=end)
