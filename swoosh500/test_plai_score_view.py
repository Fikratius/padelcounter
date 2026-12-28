"""Offline score playback fixtures with no external media or match data."""

import json
import re
import unittest

from .plai_display import Display
from .plai_score_view import render, embed


def page(sides, *, change=True, start=0, end=100):
    d = Display(change_ends=change)
    events = [dict(side=s, t=i + 0.5, availableAt=i + 1.0) for i, s in enumerate(sides)]
    scores = [d.push(e["availableAt"], e["side"]) for e in events]
    return render(events, [], scores, start, end, change)


def data(text):
    return json.loads(
        re.search(
            r'<script type="application/json" id="data">(.*?)</script>', text
        ).group(1)
    )


class ScoreViewTests(unittest.TestCase):
    def test_no_events_or_media(self):
        text = page([], end=0)
        self.assertEqual(data(text)["calls"], [])
        self.assertEqual(data(text)["initial"]["points"], ["0", "0"])
        self.assertIn("Предварительный счёт", text)
        self.assertIn("Стартовый счёт принят за 0–0", text)
        self.assertNotRegex(text, r"(?i)https?://|<(?:audio|video|iframe)|<script src=")

    def test_optional_silent_media_keeps_clock_and_points(self):
        plain = page(["near", "far"])
        preview = embed(plain, b"test")
        self.assertIn("media-src data:", preview)
        self.assertIn('muted preload="auto"', preview)
        self.assertIn('src="data:video/mp4;base64,dGVzdA=="', preview)
        self.assertNotIn('value="32"', preview)
        self.assertEqual(data(plain), data(preview))

    def test_publication_clock_not_observation(self):
        self.assertFalse(data(page(["near"], end=0.9))["calls"])
        (call,) = data(page(["near"], end=1))["calls"]
        self.assertEqual((call["contact"], call["at"]), (0.5, 1.0))
        self.assertEqual(call["score"]["points"], ["15", "0"])
        self.assertFalse(call["score"]["scoreCertified"])

    def test_gap_history_excludes_passes_and_late_or_untrusted_rows(self):
        phases = [
            dict(at=1.0, phase="preparation", reason="one_side_handling"),
            dict(at=2.0, phase="rally", reason="rally_continues"),
            dict(at=3.0, phase="settling", reason="await_reply"),
            dict(at=4.0, phase="preparation", reason="no_supported_return"),
            dict(at=5.0, phase="rally", reason="no_supported_return"),
            dict(at=6.0, phase="preparation", reason="no_supported_return"),
        ]
        d = data(render([], phases, [], 0, 5, False))
        self.assertEqual(d["gaps"], [4.0])
        self.assertEqual(len(d["notes"]), len(d["phases"]))
        self.assertEqual(d["notes"][-1], "")
        self.assertIn("передачу", d["notes"][0])
        self.assertIn("продолжается", d["notes"][1])
        self.assertIn("не определён", d["notes"][3])
        self.assertEqual(d["calls"], [])

    def test_changes_of_ends(self):
        sides = ["near"] * 5
        fixed = data(page(sides, change=False))["calls"][-1]["score"]
        swap = data(page(sides))["calls"][-1]["score"]
        self.assertEqual((fixed["nearTeam"], fixed["team"]), (0, 0))
        self.assertEqual((swap["nearTeam"], swap["team"]), (1, 1))

    def test_frozen_and_contradictory_scores_are_explicit(self):
        stopped = data(page(["near", None, "far"]))["calls"][-1]["score"]
        self.assertEqual((stopped["status"], stopped["pointCount"]), ("paused", 1))
        after = data(page(["near"] * 49, change=False))["calls"][-1]["score"]
        self.assertEqual((after["status"], after["pointCount"]), ("contradiction", 48))
        self.assertFalse(after["awarded"])

    def test_untrusted_text_and_wrong_snapshots(self):
        red = "</script><script>alert(1)</script>"
        e = dict(t=1, availableAt=1.5, side="far", evidence=red)
        s = Display().push(1.5, "far")
        phase = dict(at=1.2, phase="rally", reason=red)
        text = render([e], [phase], [s], 0, 2, False)
        self.assertNotIn(red, text)
        self.assertEqual(data(text)["phases"], [[1.2, "rally"]])
        with self.assertRaises(ValueError):
            render([e], [], [dict(s, team=0)], 0, 2, False)
        with self.assertRaises(ValueError):
            render([dict(e, t=2)], [], [s], 0, 2, False)
        with self.assertRaises(ValueError):
            render([], [phase, dict(phase, at=0.1)], [], 0, 2, False)
        with self.assertRaises(ValueError):
            render([], [], [], 0, float("nan"), False)


if __name__ == "__main__":
    unittest.main()
