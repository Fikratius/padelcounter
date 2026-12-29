import unittest
from dataclasses import dataclass, replace

from .plai_net_review import conflict


@dataclass
class Ray:
    t: float
    depth: float
    height: float
    az: float
    pitch: float
    side: int = 1


class Tape:
    times = (6, 7.1, 8)
    ready = (6.2, 7.3, 8.2)

    def __init__(self, rows):
        self.rows = rows

    def through(self, a, b):
        return [r for r in self.rows if a <= r.t <= b]


class Review(unittest.TestCase):
    def test_unsupported_approach(self):
        track = [
            Ray(5.5 + i * 0.1, 7 - i * 0.7, 2.5 - i * 0.4, 9 + i * 8, 18 - i * 4)
            for i in range(6)
        ]
        event = {
            "t": 6.0,
            "evidence": "low_after_return",
            "side": "near",
            "availableAt": 7.5,
        }
        pair = [{"xy": [x, 13], "side": 1, "observed": True} for x in (3, 7)]
        packets = [{"t": t, "readyAt": t + 0.2, "players": pair} for t in (5.4, 5.6)]
        tape = Tape(track)
        self.assertTrue(conflict(tape, packets, event))
        self.assertFalse(conflict(tape, packets[:1], event))
        self.assertFalse(conflict(tape, packets, dict(event, availableAt=7.2)))
        self.assertFalse(conflict(tape, packets, dict(event, confirmed=True)))
        packets[1]["readyAt"] = 7.6
        self.assertFalse(conflict(tape, packets, event))

    def test_incomplete_arrival(self):
        track = [
            Ray(5.8 + 0.05 * i, 1.2 + i * 0.2, 1.6 - i * 0.1, 15, 28 - i * 4, -1)
            for i in range(5)
        ]
        event = {
            "t": 6.0,
            "evidence": "one_sided_disappearance",
            "side": "far",
            "availableAt": 7.5,
        }
        self.assertTrue(conflict(Tape(track), [], event))
        track[-1] = replace(track[-1], height=0.65)
        self.assertFalse(conflict(Tape(track), [], event))


if __name__ == "__main__":
    unittest.main()
