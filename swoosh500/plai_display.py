"""Provisional on-court score from a stream of published side decisions.

Team 0 starts near the device. Call push once per decision in publication
order. The caller decides whether a serve is a fault, a let or a point.
An unknown point freezes the last supported score for the rest of this run.
"""
from math import isfinite

from .scoreboard_rules import advance


class Display:
    """Maintain only the current score, completed sets and most recent event."""

    def __init__(self, golden=True, sets_to_win=2, change_ends=False, *, provisional_end=False):
        if type(golden) is not bool or type(change_ends) is not bool:
            raise ValueError('expected boolean scoring and end-change options')
        if type(sets_to_win) is not int or sets_to_win not in (1, 2, 3):
            raise ValueError('expected 1, 2 or 3 sets to win')
        if type(provisional_end) is not bool:
            raise ValueError('expected boolean provisional_end')
        self._provisional_end = provisional_end
        self._golden = golden
        self._target = sets_to_win
        self._change_ends = change_ends
        self._score = ((0, 0), (0, 0), ('0', '0'))
        self._history = []
        self._near = 0
        self._count = 0
        self._status = 'live'
        self._t = self._kind = self._side = self._team = None

    def snapshot(self):
        """Return a detached, JSON-safe view of the most recent publication."""
        sets, games, points = self._score
        return dict(t=self._t, side=self._side, kind=self._kind, status=self._status,
                    team=self._team, awarded=self._team is not None, pointCount=self._count,
                    nearTeam=self._near if self._status == 'live' else None,
                    sets=list(sets), games=list(games), points=list(points),
                    setScores=[list(pair) for pair in self._history],
                    estimated=True, scoreCertified=False)

    def push(self, t, side, *, kind='point', observed_near=None):
        """Publish one decision at t seconds. Invalid events leave the clock intact."""
        if (type(t) not in (int, float) or not 0 <= t <= 2**53 or not isfinite(t)
                or (self._t is not None and t <= self._t)):
            raise ValueError('expected strictly increasing finite publication times')
        if side is not None and (type(side) is not str or side not in ('near', 'far')):
            raise ValueError('expected near, far or None')
        if type(kind) is not str or kind not in ('point', 'first_fault', 'let'):
            raise ValueError('expected point, first_fault or let')

        if observed_near is not None:
            if self._change_ends or type(observed_near) is not int or observed_near not in (0,1):
                raise ValueError("Invalid or competing end-change policies")
            self._near = observed_near
        self._t, self._side, self._kind, self._team = float(t), side, kind, None
        if kind != 'point' or self._status == 'paused':
            return self.snapshot()
        if self._status != 'live':
            self._status = 'finish_disputed' if self._provisional_end else 'contradiction'
            return self.snapshot()
        if side is None:
            self._status = 'paused'
            return self.snapshot()

        team = self._near if side == 'near' else 1 - self._near
        before = self._score
        after = advance(before, team, golden=self._golden)
        self._team, self._score = team, after
        self._count += 1
        set_won = before[0] != after[0]
        if set_won:
            final = list(before[1])
            final[team] += 1
            self._history.append(tuple(final))
        if max(after[0]) == self._target:
            self._status = 'finish_pending' if self._provisional_end else 'finished'
        elif self._change_ends:
            if before[1] == (6, 6):
                # A tie-break ending at a multiple of six triggers one swap.
                swap = set_won or sum(map(int, after[2])) % 6 == 0
            else:
                swap = before[1] != after[1] and sum(before[1]) % 2 == 0
            if swap:
                self._near = 1 - self._near
        return self.snapshot()
