"""Identity filtering keeps the camera clock and original evidence intact."""

import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from . import rig_input
from .plai_ray_identity import clean
from .test_plai_ray_conflict import packet

HEADER = {
    "schema": "swoosh-rays-v1",
    "matchId": "masked-rig",
    "clockId": "twin-pixels",
    "fps": 30,
    "mountSide": 1,
    "firstServerSide": 1,
    "nearTeam": 0,
    "start": 0,
    "format": "golden",
    "setsToWin": 2,
}


def run(rows, fps=30):
    with TemporaryDirectory() as root:
        src, dest = Path(root) / "source", Path(root) / "filtered"
        head = dict(HEADER, fps=fps)
        src.write_text("".join(json.dumps(r) + "\n" for r in [head, *rows]))
        audit = clean(src, dest)
        header, *filtered = map(json.loads, dest.read_bytes().splitlines())
        if head != header:
            raise AssertionError("Header changed")
        return audit, filtered


class RayIdentityTests(unittest.TestCase):
    def test_wrong_facing_lens_rejected_even_if_pair_would_be_removed(self):
        for side in (1, -1):
            rows = [packet(0, side * 8), packet(1 / 30, side * 8)]
            pair = packet(2 / 30, -side * 7)
            # The average points into the expected half despite one bad lens.
            for ray, x in zip(pair["candidates"], (0.01, -0.08), strict=True):
                ray["direction"] = [side * x, math.sqrt(1 - x * x), 0]
            with self.assertRaisesRegex(ValueError, "Invalid quartet ray"):
                run([*rows, pair])

    def test_single_prior_is_ambiguous(self):
        data = [packet(0, 8), packet(1 / 30, -7, mono=True)]
        audit, rows = run(data)
        self.assertEqual(rows, data)
        self.assertEqual(audit["audit"][0]["reason"], "ambiguous")
        self.assertEqual(audit["removedObservations"], 0)

    def test_unreachable_ray_requires_two_anchors_and_preserves_clock(self):
        for fps in (30, 50):
            for side in (1, -1):
                data = [
                    packet(0, side * 7.5),
                    packet(1 / fps, side * 8),
                    packet(2 / fps, -side * 7, mono=True),
                ]
                data[-1]["players"] = {
                    "t": 2 / fps,
                    "readyAt": 2 / fps + 0.2,
                    "players": [],
                }
                audit, rows = run(data, fps)
                self.assertEqual(rows, data[:2] + [dict(data[2], candidates=[])])
                self.assertEqual(audit["removedObservations"], 1)
                self.assertEqual(audit["removedRows"], 1)
                self.assertEqual(audit["audit"][0]["supportT"], 0)
                self.assertEqual(
                    audit["audit"][0]["removedIds"],
                    [data[2]["candidates"][0]["observationId"]],
                )
                self.assertFalse(audit["scoreEligible"])
                _, extended = run(data + [packet(3 / fps, side * 8)], fps)
                self.assertEqual(extended[:3], rows)

    def test_retain_only_the_consistent_lens_in_split_pair(self):
        for side in (1, -1):
            # One lens still observes the outgoing ball. The other has
            # switched to a nearby ball, creating spurious triangulation.
            data = [
                packet(0, side * 8),
                packet(1 / 30, side * 8),
                packet(2 / 30, side * 8),
            ]
            good = data[-1]["candidates"][0]
            bad = packet(2 / 30, side * 0.6)["candidates"][1]
            for pair in ([good, bad], [bad, good]):
                data[-1]["candidates"] = pair
                audit, rows = run(data)
                self.assertEqual(rows[-1]["candidates"], [good])
                self.assertEqual(audit["audit"][0]["reason"], "diverging_lens")

    def test_stereo_depth_noise_does_not_remove_good_angles(self):
        data = [packet(0, 8), packet(1 / 30, 8), packet(2 / 30, 3)]
        audit, rows = run(data)
        self.assertEqual(rows, data)
        self.assertEqual(audit["conflicts"], 1)
        self.assertEqual(audit["removedRows"], 0)

    def test_keep_near_net_crossing_and_forget_stale_anchors(self):
        data = [packet(0, 1.5), packet(1 / 30, 0.9), packet(2 / 30, -1)]
        self.assertEqual(run(data)[1], data)
        data = [packet(0, 8), packet(1 / 30, 8)]
        data += [dict(packet(i / 30, 8), candidates=[]) for i in range(2, 8)]
        data.append(packet(8 / 30, -8))
        self.assertEqual(run(data)[1], data)

    def test_never_remove_unreleased_or_invalid_input_to_hide_an_error(self):
        with TemporaryDirectory() as root:
            src, dest = Path(root) / "input", Path(root) / "output"
            q = packet(2 / 30, -8, mono=True)
            q["candidates"][0]["readyAt"] += 0.01
            src.write_text(
                "".join(
                    json.dumps(r) + "\n"
                    for r in [HEADER, packet(0, 8), packet(1 / 30, 8), q]
                )
            )
            with self.assertRaises(ValueError):
                clean(src, dest)
            self.assertFalse(dest.exists())
            with self.assertRaises(FileExistsError):
                clean(src, src)
            with rig_input.acquisition("physical-net"), self.assertRaises(ValueError):
                clean(src, dest)

    def test_never_rewrite_unrelated_or_multivalued_frames(self):
        mixed = packet(2 / 30, 7, mono=True)
        mixed["candidates"] += packet(2 / 30, -7, mono=True)["candidates"]
        data = [packet(0, 8), packet(1 / 30, 8), mixed]
        self.assertEqual(run(data)[1], data)
