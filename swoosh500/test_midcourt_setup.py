"""Conservative midcourt guard on a provisional pause."""

from unittest import TestCase

from .plai_service_setup import reason


def example(side):
    event = {
        "t": 10,
        "availableAt": 12.8,
        "start": 6,
        "side": "near" if side < 0 else "far",
        "evidence": "quiet_after_exchange",
        "scoreEligible": False,
    }
    rows = []
    for i in range(-10, 12):
        t = 10 + i / 5
        observed = [
            {
                "xy": [x, 10 + side * y],
                "observed": True,
                "side": side if y > 0 else -side,
            }
            for x, y in [(2, 5.25), (6, 8), (2, -6.5), (8, -7.3)]
        ]
        pose = {"players": observed, "t": t, "readyAt": t + 0.2}
        rows.append({"players": pose, "t": t, "readyAt": t + 0.2})
    return event, rows


class MidcourtSetup(TestCase):
    def test_sustained_on_both_ends(self):
        for side in (-1, 1):
            e, rows = example(side)
            self.assertEqual(reason(e, rows), "waiting_midcourt")
            self.assertIsNone(reason(e, rows[:-1]))
            self.assertIsNone(reason(e, rows[1:]))
            self.assertIsNone(reason(dict(e, start=9), rows))
            self.assertIsNone(reason(dict(e, availableAt=12.2), rows))
            self.assertIsNone(reason(dict(e, side="near" if side > 0 else "far"), rows))

    def test_do_not_suppress_live_or_protected_points(self):
        e, rows = example(1)
        for override in (
            {"evidence": "lost_flight"},
            {"serve": True},
            {"manual": True},
            {"metricContact": 9.8},
            {"confirmed": True},
            {"scoreEligible": True},
            {"impact": "net"},
        ):
            self.assertIsNone(reason(dict(e, **override), rows))
        # A partner moving sideways, a server coming in, both receivers
        # on one side of the centre line or a receiver approaching the net.
        for index, position in [
            (0, [3.5, 15.25]),
            (1, [6, 16.75]),
            (2, [8, 3.5]),
            (3, [8, 4.5]),
        ]:
            event, packets = example(1)
            packets[5]["players"]["players"][index]["xy"] = position
            self.assertIsNone(reason(event, packets))

    def test_predictions_duplicates_and_late_poses_never_count(self):
        for case in ("late_row", "late_packet", "prediction", "duplicate"):
            e, rows = example(-1)
            row = rows[-1]
            if case == "late_row":
                row["readyAt"] = 13
            if case == "late_packet":
                row["players"]["readyAt"] = 13
            if case == "prediction":
                row["players"]["players"][0]["observed"] = False
            if case == "duplicate":
                row["players"] = rows[-2]["players"]
            self.assertIsNone(reason(e, rows))
