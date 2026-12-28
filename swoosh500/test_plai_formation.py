"""Synthetic checks for anonymous server and service-side estimates."""
import unittest
from swoosh500.plai_formation import Detector, LOOK


def jerseys(near=True, center=False, length=75):
    tops = [(300, 175), (175, 75), (258, 31), (208, 28)] if near else [
        (410, 175), (80, 175), (260, 47), (238 if center else 210, 27)]
    return [dict(tick=i, scoreEligible=False, **{
        key: [[65, x, y]] for key, (x, y) in zip(('black', 'light', 'green', 'blue'), tops)
    }) for i in range(length)]


def flight(near=True, start=60, center=False):
    def spot(i):
        x = 300-3*i if near else (238 if center else 210)+2*i
        y = 158-5*i if near else 32+5*i
        return dict(frame=start+i, readyFrame=start+i+12, x=2*x, y=2*y,
                    provenance="source_candidate", scoreEligible=False)
    return [spot(i) for i in range(23)]


class FormationTest(unittest.TestCase):
    def test_near_serves_from_right(self):
        d = Detector(jerseys(), flight())
        e, = list(d.scan())
        self.assertEqual((e["server"], e["half"], e["pair"]), ("black", "near", 0))
        self.assertEqual((e["imageSide"], e["serveSide"]), ("right", "right"))
        self.assertEqual(e["confidence"], "high")
        self.assertAlmostEqual(e["availableAt"]-e["t"], LOOK)
        self.assertFalse(e["scoreEligible"])

    def test_far_camera_left_is_server_right(self):
        e = Detector(jerseys(False), flight(False)).at(2.)
        self.assertEqual((e["server"], e["half"], e["pair"]), ("blue", "far", 1))
        self.assertEqual((e["imageSide"], e["serveSide"]), ("left", "right"))
        self.assertEqual(e["confidence"], "high")

    def test_center_lane_abstains(self):
        e = Detector(jerseys(False, True), flight(False, center=True)).at(2.)
        self.assertEqual(e["server"], "blue")
        self.assertIsNone(e["serveSide"])
        self.assertIsNone(e["imageSide"])
        self.assertNotEqual(e["confidence"], "high")

    def test_no_ball_or_no_identifiable_players(self):
        d = Detector(jerseys(), [])
        self.assertFalse(list(d.scan()))
        self.assertIsNone(d.at(2.)["server"])
        rows = jerseys()
        for row in rows:
            row["green"] = []
        self.assertEqual(Detector(rows, flight()).at(2.)["confidence"], "unknown")

    def test_cannot_see_beyond_release(self):
        a = Detector(jerseys(length=32), flight()).at(2.)
        b = Detector(jerseys(), flight()+flight(False, start=150)).at(2.)
        self.assertEqual(a, b)
        self.assertIsNone(Detector(jerseys(length=23), flight()).at(2.)["server"])

    def test_forbid_reference_fields_and_bad_clocks(self):
        for field in ("winner", "score", "server"):
            rows = jerseys()
            rows[0][field] = 1
            with self.assertRaises(ValueError):
                Detector(rows, flight())
        with self.assertRaises(ValueError):
            Detector(jerseys()[1:], flight())
        with self.assertRaises(ValueError):
            Detector(jerseys(), list(reversed(flight())))
        with self.assertRaises(ValueError):
            Detector(jerseys(), flight()).at(-1)


if __name__ == "__main__":
    unittest.main()
