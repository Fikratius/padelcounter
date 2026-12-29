"""Synthetic virtual net rays, including cuts at the publication deadline."""

import math
import unittest
from dataclasses import replace
from types import SimpleNamespace

from .plai_rig_exchange import Bearing, bearing
from .plai_wall_gap import _impact, approaching_post, recover


def sweep(sign=1, half=1, rate=30, vz=-1.3):
    samples = []
    rays = {}
    origin = 6.0
    for i in range(round(0.4 * rate) + 1):
        u = -0.5 + i / rate
        dt = -math.expm1(-0.22 * u) / 0.22
        x = sign * (3.1 + 6.9 * dt)
        y = half * (0.64 + 14 * dt)
        z = 1.86 + vz * dt - 9.81 * (u - dt) / 0.22
        t = u + origin
        rays[t] = []
        for j, w in enumerate([-0.06, 0.06]):
            v = (y, w * -1 + x, z - 0.76)
            rays[t].append(
                {
                    "side": -half,
                    "origin": [0, w, 0.76],
                    "direction": [a / math.hypot(*v) for a in v],
                    "observationId": str(j),
                    "camera": f"{-half}:{j}",
                }
            )
        samples.append(bearing(t, rays[t]))
    return samples, Bearing(origin + 0.35, half, sign * 48, 7), rays


def tape(rows, until):
    times = [q.t for q in rows] + [until]
    return SimpleNamespace(
        times=times,
        ready=[t + 0.2 for t in times],
        through=lambda a, b: [q for q in rows if a <= q.t <= b],
    )


def shot():
    pre, post, rays = sweep()
    prev = [Bearing(4.5 + i / 30, -1, 4, 5) for i in range(7)]
    prev.extend(Bearing(5 + i / 30, 1, 10, 10) for i in range(8))
    tail = [replace(post, t=post.t + 0.05 * i, az=48 - 2 * i) for i in range(11)]
    rows = prev + pre + tail
    e = {
        "t": tail[-1].t,
        "start": 4.5,
        "availableAt": 9.0,
        "reason": "airborne_uncertain",
        "evidence": "lost_flight",
        "scoreEligible": False,
    }
    return rows, rays, e


class SideRebound(unittest.TestCase):
    def test_either_post_both_halves_both_rates(self):
        for half in (-1, 1):
            for sign in (-1, 1):
                for rate in (30, 50):
                    when = _impact(*sweep(sign, half, rate))
                    self.assertTrue(6.18 < when < 6.38)

    def test_downward_drive_and_unobserved_side_do_not_win(self):
        self.assertIsNone(_impact(*sweep(vz=-9)))
        rows, q, rays = sweep()
        self.assertIsNone(_impact(rows, replace(q, az=-q.az), rays))
        self.assertIsNone(_impact(rows, replace(q, pitch=-2), rays))
        self.assertIsNone(_impact(rows, replace(q, t=q.t + 1), rays))
        self.assertIsNone(_impact([replace(x, depth=math.nan) for x in rows], q, rays))

    def test_not_a_serve_or_a_late_return(self):
        rows, rays, e = shot()
        call = recover(tape(rows, 8.8), e, rays)
        self.assertEqual(call["side"], "far")
        self.assertFalse(call["scoreEligible"])
        self.assertFalse(call["confirmed"])
        self.assertEqual(call["availableAt"], e["availableAt"])
        self.assertIsNone(recover(tape(rows, 7.2), e, rays))
        for key in ("serve", "weakServe", "confirmed", "scoreEligible"):
            self.assertIsNone(recover(tape(rows, 8.8), {**e, key: True}, rays))
        reply = Bearing(7.3, -1, 20, 18, depth=2.0)
        self.assertIsNone(recover(tape(rows + [reply], 8.8), e, rays))
        later = tape(rows + [replace(reply, t=9.3)], 9.4)
        later.times.insert(-2, 8.8)
        later.ready.insert(-2, 9.0)
        self.assertEqual(recover(later, e, rays), call)

    def test_post_sweep_cannot_use_unreleased_packets(self):
        q = {
            "t": 3.0,
            "availableAt": 5.0,
            "evidence": "quiet_after_exchange",
            "side": "far",
        }
        g = [Bearing(4.62 + i * 0.04, 1, 53 + i * 7, 9) for i in range(4)]
        self.assertTrue(approaching_post(tape(g, 4.8), q))
        self.assertFalse(approaching_post(tape(g, 4.8), {**q, "availableAt": 4.92}))
        self.assertFalse(approaching_post(tape(g, 4.8), {**q, "confirmed": True}))
        self.assertFalse(
            approaching_post(tape([replace(p, pitch=-6) for p in g], 4.8), q)
        )
