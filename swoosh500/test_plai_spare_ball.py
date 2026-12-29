"""Synthetic bearing tests. The score, match identity and players are absent."""

import unittest
from dataclasses import replace

from .plai_rig_exchange import Bearing
from .plai_spare_ball import filter_spares, handling


def arc(t, side, pitch, depth=None, height=1, az=0, n=10, fps=30):
    return [
        Bearing(t + i / fps, side, az, pitch)
        if depth is None
        else Bearing(t + i / fps, side, az, pitch, depth, 0, height)
        for i in range(n)
    ]


def call(t, **changes):
    event = {"start": t - 3, "t": t, "availableAt": t + 0.5, "evidence": "lost_flight"}
    return {**event, **changes}


def check(rows, **changes):
    return handling(rows, call(rows[-1].t, **changes))


class Tape:
    def __init__(self, rows):
        self.rows = rows
        self.times = [q.t for q in rows]
        self.ready = [t + 0.2 for t in self.times]

    def through(self, start, end):
        return [q for q in self.rows if start <= q.t <= end]


class Handoffs(unittest.TestCase):
    def test_slow_pickup_but_not_a_fast_approach_or_a_deep_receiver(self):
        for side in (-1, 1):
            for fps in (30, 50):
                start = arc(0, side, 8, 2, 1.2, fps=fps)
                end = arc(1.4, -side, -4, 2, 0.6, fps=fps)
                self.assertEqual(check(start + end), "shallow_pickup")
                self.assertIsNone(check(start + arc(0.75, -side, -4, 2, 0.6, fps=fps)))
                self.assertIsNone(check(start + arc(1.4, -side, -4, 6, 0.6, fps=fps)))
                self.assertIsNone(check(start + end[:2]))

    def test_low_edge_pass_requires_support_and_a_sustained_low_track(self):
        source = arc(0, 1, 0, 3)
        target = arc(1, -1, -7, az=-55)
        self.assertEqual(check(source + target), "low_edge_pass")
        self.assertIsNone(check(source + target[:4]))
        self.assertIsNone(check(arc(0, 1, 0) + target))
        self.assertIsNone(check(source + arc(1, -1, -7, az=-24)))

    def test_detached_pickup_and_lateral_toss(self):
        source = arc(0, 1, -7)
        self.assertEqual(check(source + arc(1.3, -1, -8, 2, 0.4)), "detached_pickup")
        self.assertIsNone(check(source + arc(0.5, -1, -8, 2, 0.4)))
        toss = [replace(q, lateral=i * 0.2) for i, q in enumerate(arc(1.2, -1, 5, 5))]
        self.assertEqual(check(source + toss), "lateral_toss")
        self.assertIsNone(check(source + arc(1.2, -1, 5, 5)))
        self.assertIsNone(check(source + toss + [Bearing(1.55, -1, 0, 4, 8, 2, 1.3)]))

    def test_short_loft_but_not_deep_lob_floor_return_or_continued_exchange(self):
        src = [
            replace(q, depth=5 - i * 0.3, height=1 + i * 0.17)
            for i, q in enumerate(arc(0, -1, 12, 5))
        ]
        dst = [
            replace(q, depth=2 + i * 0.3, height=2.5 - i * 0.17)
            for i, q in enumerate(arc(0.8, 1, 12, 2))
        ]
        self.assertEqual(check(src + dst), "short_lofted_pass")
        self.assertIsNone(check(src + dst, start=-5))
        self.assertIsNone(check(src + dst + [Bearing(1.2, 1, 0, 0, 9, 0, 1)]))
        self.assertIsNone(check([replace(src[0], height=0.1)] + src[1:] + dst))
        self.assertIsNone(check([replace(q, depth=7 - q.depth) for q in src] + dst))

    def test_detached_high_fragment_requires_separate_low_stereo_track(self):
        other = arc(0, 1, 8, 3)
        low = arc(1, -1, -2, 5, 0.6)
        high = arc(2.4, -1, 25)
        self.assertEqual(check(other + low + high), "detached_toss")
        self.assertIsNone(check(other + high))
        self.assertIsNone(check(other + low + arc(2.4, -1, 25, 3, 2)))

    def test_contact_protection(self):
        rows = arc(0, 1, 8, 2) + arc(1.5, -1, -4, 2, 0.6)
        for changes in (
            {"confirmed": True},
            {"scoreEligible": True},
            {"evidence": "projected_side_wall"},
            {"start": None},
        ):
            self.assertIsNone(check(rows, **changes))

    def test_prefix_release_immutable_rejections_and_later_point(self):
        rows = arc(40, 1, 8, 2) + arc(41.5, -1, -4, 2, 0.6, n=3)
        t = rows[-1].t
        old = {"availableAt": 30, "reason": "same_exchange"}
        e = call(t)
        expected = ([], [old, dict(e, reason="low_feed", check="shallow_pickup")])
        self.assertEqual(filter_spares(Tape(rows), [e], [old]), expected)
        early = call(t, availableAt=t + 0.19)
        self.assertEqual(filter_spares(Tape(rows), [early], []), ([early], []))
        later = call(53)
        tape = Tape(rows + arc(t + 0.05, 1, 25, 8, 3) + arc(52.7, -1, 12, 7, 1.5))
        kept, removed = filter_spares(tape, [e, later], [old])
        self.assertEqual(kept, [later])
        self.assertEqual(removed, expected[1])
        self.assertEqual(e, call(t))


class DisconnectedFragments(unittest.TestCase):
    def test_extreme_roll_and_centre_pickup_are_not_a_single_trajectory(self):
        for direction in (-1, 1):
            source = arc(0, direction, -2, 4, 0.6, az=direction * 65)
            target = [
                replace(q, height=2 - i * 0.2)
                for i, q in enumerate(arc(1, -direction, 15, 4))
            ]
            self.assertEqual(check(source + target), "post_to_centre")
            self.assertIsNone(check(arc(0, direction, -2, 4, 0.6, az=23) + target))
            self.assertIsNone(check(source + [replace(p, depth=8) for p in target]))
            self.assertIsNone(check(source + [replace(p, t=p.t - 0.6) for p in target]))

    def test_depth_jump_on_a_low_tail_but_not_a_coherent_drop(self):
        for fps in (30, 50):
            source = arc(0, 1, -3, 8, 0.4, fps=fps)
            tail = arc(1, 1, -2, 7, 0.5, fps=fps)
            self.assertIsNone(check(source + tail))
            source[2] = replace(source[2], depth=3)
            self.assertEqual(check(source + tail), "broken_low_track")
            self.assertIsNone(check(source + arc(1, 1, 3, 7, 1.2)))
            self.assertIsNone(check(source + tail, confirmed=True))

    def test_flank_requires_two_low_deep_pieces_on_same_side_and_lane(self):
        a = [replace(q, lateral=2) for q in arc(1, -1, 4, 7, 1.2)]
        b = [replace(q, lateral=2.5) for q in arc(2, -1, 4, 8, 1.4)]
        self.assertEqual(check(a + b), "same_flank_handling")
        self.assertIsNone(check(arc(0, 1, 14, 5) + a + b))
        self.assertIsNone(check(a + [replace(q, lateral=-2) for q in b]))
        self.assertIsNone(check(a + [replace(q, height=0.3) for q in b]))

    def test_one_lens_pass_beside_post_but_not_a_stereo_reply(self):
        source = arc(0, 1, 3, az=70, n=24)
        target = arc(1, -1, -2, 6, 0.5, az=23)
        self.assertEqual(check(source + target), "post_pass")
        self.assertIsNone(
            check([replace(p, depth=5, height=2) for p in source] + target)
        )
        self.assertIsNone(check(source + [replace(p, az=-23) for p in target]))
        self.assertIsNone(check(source + arc(1, -1, 12, 6, 2)))


class RepeatHandling(unittest.TestCase):
    def check_pass(self, rows, reason, evidence="lost_flight"):
        e = call(rows[-1].t, evidence=evidence, start=rows[0].t)
        tape = Tape(rows)
        self.assertEqual(filter_spares(tape, [e], []), ([e], []))
        for flags in (
            {"scoreEligible": True},
            {"confirmed": True},
            {"availableAt": rows[-1].t},
        ):
            protected = dict(e, **flags)
            self.assertEqual(
                filter_spares(tape, [protected], [], check_repeats=True),
                ([protected], []),
            )
        self.assertEqual(
            filter_spares(tape, [e], [], check_repeats=True),
            ([], [dict(e, reason="low_feed", check=reason)]),
        )

    def test_short_central_toss_from_net_and_deep_attack(self):
        for side in (-1, 1):
            first = arc(0, side, 20, 2, 2)
            mid = [
                replace(q, pitch=18 + i * 2)
                for i, q in enumerate(arc(1, side, 20, 2, 2))
            ]
            dst = [
                replace(q, height=2 - i * 0.18, depth=2 + i * 0.25)
                for i, q in enumerate(arc(2, -side, 5, 2))
            ]
            self.check_pass(first + mid + dst, "short_central_toss", "low_after_return")
            for track in (
                first + [replace(q, depth=6) for q in mid] + dst,
                first + mid + [replace(q, depth=q.depth + 4) for q in dst],
                first + mid + [replace(q, t=q.t - 0.4) for q in dst],
            ):
                self.assertIsNone(
                    handling(track, call(track[-1].t), check_repeats=True)
                )

    def test_pickup_and_separate_edge_speck_need_held_object(self):
        held = arc(0, -1, 23, 1, 1.2, n=24)
        toss = arc(0.9, 1, 12, 2, az=-20)
        edge = arc(2.4, 1, -12, az=70, n=5)
        self.check_pass(held + toss + edge, "pickup_by_net", "low_edge_exit")
        e = call(edge[-1].t, evidence="low_edge_exit")
        self.assertIsNone(handling(held[:5] + toss + edge, e, check_repeats=True))
        self.assertIsNone(
            handling(
                held + toss + [replace(q, depth=2, height=0.3) for q in edge],
                e,
                check_repeats=True,
            )
        )
        self.assertIsNone(
            handling(
                held + toss + [replace(q, az=-70) for q in edge], e, check_repeats=True
            )
        )

    def test_opposite_lob_and_deep_second_ball(self):
        for side in (-1, 1):
            first = arc(0, side, 35, 4, 3)
            mid = [
                replace(q, height=2.6 - 0.10 * i)
                for i, q in enumerate(arc(1, -side, 22, 2))
            ]
            dst = [
                replace(q, height=0.6 + i * 0.06)
                for i, q in enumerate(arc(2.4, side, 0, 7))
            ]
            self.check_pass(first + mid + dst, "separate_rising_ball")
            for end in (
                [replace(q, az=i) for i, q in enumerate(dst)],
                [replace(q, height=0.9) for q in dst],
            ):
                self.assertIsNone(
                    handling(first + mid + end, call(end[-1].t), check_repeats=True)
                )

    def test_separate_lateral_roll_after_grounded_ball(self):
        prev = arc(0, 1, 10, 5) + arc(0.85, 1, -5, 6, 0.15)
        dst = [
            replace(q, lateral=i * 0.2) for i, q in enumerate(arc(2.5, 1, -3, 6, 0.6))
        ]
        self.check_pass(prev + dst, "low_sideways_pass")
        self.assertIsNone(
            handling(
                prev
                + [replace(q, depth=q.depth + i * 0.25) for i, q in enumerate(dst)],
                call(dst[-1].t),
                check_repeats=True,
            )
        )
