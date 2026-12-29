import unittest

from .plai_native_identity import clean


def tape(pixels):
    return [{"frame": i, "x": x, "y": y} for i, (x, y) in enumerate(pixels)]


class IsolatedJump(unittest.TestCase):
    def test_flight_on_either_side(self):
        pts = [(320, 60), (324, 350), (330, 59), (335, 59), (340, 59)]
        for seq in [pts, pts[::-1]]:
            rows = tape(seq)
            self.assertEqual(clean(rows), [r for r in rows if r["y"] != 350])

    def test_two_competing_tracks_both_kept(self):
        rows = tape(
            [
                (20, 20),
                (24, 20),
                (28, 20),
                (260, 180),
                (36, 20),
                (260, 176),
                (260, 174),
                (260, 172),
            ]
        )
        self.assertEqual(clean(rows), rows)

    def test_turn_kept(self):
        rows = tape([(100, 80), (147, 80), (190, 80), (150, 80), (125, 80)])
        self.assertEqual(clean(rows), rows)

    def test_require_support(self):
        rows = tape([(390, 200), (720, 90), (394, 200), (417, 225), (452, 220)])
        self.assertEqual(clean(rows), rows)
        self.assertEqual(clean(rows[:3]), rows[:3])

    def test_long_gap_not_repaired(self):
        rows = tape([(320, 60), (324, 350), (330, 59), (335, 59), (340, 59)])
        rows[0]["frame"] = -2
        self.assertEqual(clean(rows), rows)

    def test_wide_skip_kept(self):
        rows = tape([(330, 100), (440, 300), (470, 100), (510, 110), (550, 120)])
        self.assertEqual(clean(rows), rows)


class NativeSwitch(unittest.TestCase):
    def test_opt_in_guard_precedes_estimation_and_preserves_missing_tick(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from . import plai_native_scene as native

        rows = tape([(320, 60), (324, 350), (330, 59), (335, 59), (340, 59)])
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            model = d / "appearance.json"
            movie = d / "sample.mp4"
            marks = d / "marks.json"
            model.write_text("{}")
            movie.write_bytes(b"mocked pixels")
            marks.write_text(
                json.dumps(
                    {
                        "marks": [],
                        "videoSha256": native.digest(movie),
                        "appearanceSha256": native.digest(model),
                    }
                )
            )
            for guard in (False, True):
                with (
                    patch.object(native, "geometry", return_value=(None, 1.2)),
                    patch.object(native, "observe", return_value=(rows, [], 5)),
                    patch.object(
                        native,
                        "positions",
                        return_value={
                            "coverage": {"renderedPositions": 0},
                            "positions": [[i / 30, None] for i in range(5)],
                        },
                    ) as estimate,
                ):
                    result = native.run(
                        movie, model, marks, d / str(guard), guard_identity=guard
                    )
                    _, kept, n = estimate.call_args.args
                    self.assertEqual(n, 5)
                    self.assertEqual(
                        [r["frame"] for r in kept],
                        [0, 2, 3, 4] if guard else list(range(5)),
                    )
                    self.assertEqual(
                        result,
                        {
                            "renderedPositions": 0,
                            "isolatedJumpCandidates": 1,
                            "restoredBesideJumps": 0,
                        }
                        if guard
                        else {"renderedPositions": 0},
                    )


class IndependentDepth(unittest.TestCase):
    def test_neighbour_must_use_original_ray_and_leave_jump_empty(self):
        import numpy as np

        from .plai_flash_scene import POSE, Camera, project
        from .plai_native_identity import recover

        cam = Camera(POSE)
        for direction in (1, -1):
            points = [
                [4 + 0.2 * i, 14, 2 - 0.5 * 9.81 * (i / 30) ** 2] for i in range(5)
            ]
            guessed = (cam.center + 1.03 * (points[0] - cam.center)).tolist()
            blank = [[i / 30, None] for i in range(5)]
            positions = [[i / 30, p] for i, p in enumerate(points[::direction])]
            missing, skip = (0, 1) if direction == 1 else (4, 3)
            positions[missing][1] = positions[skip][1] = None
            blank[missing][1] = guessed
            blank[skip][1] = [1, 2, 3]
            base = {
                "positions": positions,
                "coverage": {"renderedPositions": 3, "estimatedDepths": 3},
                "provenance": [None] * 5,
            }
            alt = {"positions": blank, "provenance": ["bearing_with_depth_prior"] * 5}
            recover(cam, base, alt, {skip})
            self.assertIsNone(positions[skip][1])
            self.assertEqual(base["coverage"]["restoredBesideJumps"], 1)
            got = positions[missing][1]
            np.testing.assert_allclose(got, points[0], atol=1e-6)
            np.testing.assert_allclose(
                project(cam, np.array([got])), project(cam, np.array([guessed]))
            )

    def test_no_distant_changes_or_synthetic_positions(self):
        from copy import deepcopy

        from .plai_native_identity import recover

        base = {
            "positions": [[i / 30, None] for i in range(20)],
            "coverage": {"renderedPositions": 0},
            "provenance": [None] * 20,
        }
        alt = deepcopy(base)
        alt["positions"][10][1] = [4, 4, 1]
        alt["provenance"][10] = "interpolated"
        recover(None, base, alt, {2})
        self.assertIsNone(base["positions"][10][1])
        with self.assertRaises(ValueError):
            recover(None, base, alt, {9})
        alt["positions"][10][0] += 0.1
        with self.assertRaises(ValueError):
            recover(None, base, alt, {9})
