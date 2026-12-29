"""Require a real crossing and return before overruling slow player motion."""

import unittest
from dataclasses import replace

from .plai_between import _attacking_exchange
from .plai_rig_exchange import Bearing


class Attack(unittest.TestCase):
    @staticmethod
    def arcs(fps, sign):
        return [
            Bearing(i / fps + start, sign * side, 0, 21 - 25 * i / (fps // 4), 4)
            for start, side in [(0, 1), (0.6, -1), (1.2, 1)]
            for i in range(fps // 4 + 1)
        ]

    def test_return(self):
        for fps in [30, 50]:
            for sign in [1, -1]:
                self.assertTrue(_attacking_exchange(self.arcs(fps, sign)))

    def test_not_a_return(self):
        rows = self.arcs(30, 1)
        for track in [
            rows[:8] + rows[15:],
            rows[:8] + rows[16:],
            [replace(q, depth=float("nan")) for q in rows],
            [replace(q, side=1) for q in rows],
            [replace(q, pitch=2) if q.side == -1 else q for q in rows],
            [replace(q, t=q.t + 1) if q.t >= 1 else q for q in rows],
            rows + [replace(rows[-1], t=3)],
        ]:
            self.assertFalse(_attacking_exchange(track))
