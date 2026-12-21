"""Small synthetic checks for the temporal head. No rendering jobs or downloads."""
import json
from pathlib import Path
import tempfile
import unittest

import torch
from benchmark.twin.decision import decide_segment

from benchmark.twin.event_model import (EventNet, metrics, predict, prepare,
                                        read_splits, train_file)


def motion(side=1, n=80):
    frames = []
    for t in range(n):
        visible = [[.2 + t/200, .3, .8], [.4, .45, .6]]
        hidden = [[-1., -1., 0.], [-1., -1., 0.]]
        frames.append(hidden + visible if side == 1 else visible + hidden)
    return frames


def example(key, split, side, mount=1):
    return dict(id=str(key), split=split, fps=50, mount=mount,
                winner=side, kind="not_a_feature", frames=motion(side or 1))


class TemporalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_duration_and_missing_tail_do_not_enter_tensor(self):
        frames = motion()
        blank = [[-1., -1., 0.]] * 4
        x, reason = prepare(frames, 50)
        self.assertIsNone(reason)
        self.assertEqual(x.shape, (64, 4, 3))
        torch.testing.assert_close(x, prepare([blank]*15 + frames + [blank]*30, 50)[0])
        torch.testing.assert_close(x, prepare([f for f in frames for _ in range(2)], 100)[0])

    def test_blind_last_window_vetoes_even_confident_awards(self):
        class Confident(torch.nn.Module):
            def forward(self,tracks):
                return torch.tensor([[10.,0.,0.]])
        for fps in (50,100):
            past = [f for f in motion() for _ in range(fps//50)]
            blind = [[[-1,-1,0]]*4]*(64*(fps//50))
            d = decide_segment(Confident(),past+blind,1,fps,64,.6)
            self.assertEqual(d['unfiltered'],-1)
            self.assertIsNone(d['winner'])
            self.assertEqual(d['reviewReason'],'blind_final_window')
            self.assertFalse(d['scoreEligible'])
            self.assertEqual(decide_segment(Confident(),past+blind[:-1],1,fps,64,.6)['winner'],-1)

    def test_sparse_and_empty_data(self):
        model = EventNet().eval()
        blank = [[-1., -1., 0.]] * 4
        for seq in [[], [blank]*150, motion(n=18), [blank]*65+motion(n=3)]:
            answer = predict(model, seq, 1, 50)
            self.assertIsNone(answer["winner"])
            self.assertTrue(answer["reviewReason"])
            self.assertFalse(answer["scoreEligible"])
        seq = motion()
        for row in seq:
            row[2] = [-1., -1., 0.]
        self.assertIsNotNone(predict(model, seq, 1, 50)["probabilities"])
        with self.assertRaises(ValueError):
            prepare([[[-1., -1., .3]] * 4], 50)
        with self.assertRaises(ValueError):
            prepare([[[0., 0., 1.]] * 3], 50)

    def test_swapping_pairs_and_mount(self):
        model = EventNet().eval()
        a = motion()
        b = [v[2:] + v[:2] for v in a]
        p = predict(model, a, 1, 50)
        q = predict(model, b, -1, 50)
        for k in ("-1", "1", "review"):
            self.assertAlmostEqual(p["probabilities"][k], q["probabilities"][k])
        self.assertIsNone(predict(model, a, 1, 50, threshold=1)["winner"])

    def test_review_is_in_denominator(self):
        r = metrics([1, 1, -1, None], [1, None, 1, 1])
        self.assertEqual(r["correct_fraction_of_points"], 1/3)
        self.assertEqual(r["coverage_on_points"], 2/3)
        self.assertEqual(r["false_awards_on_review"], 1)
        self.assertEqual(r["three_way_accuracy"], .25)
        self.assertIsNone(metrics([1], [None])["precision_when_proposed"])

    def test_fit_roundtrip_and_split_isolation(self):
        items = [example(i, split, side) for i, (split, side) in enumerate(
            [(name, s) for name in ("train", "val", "test") for s in (-1, 1, None)])]
        items[-1]["frames"] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "input.jsonl"

            def write(rows):
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))

            write(items + [dict(items[0], split="test")])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_splits(path)
            write(items)
            report = train_file(path, root/"a", epochs=2)
            self.assertEqual(report["splits"]["test"]["usable_windows"], 2)
            self.assertEqual(report["splits"]["test"]["decision"]["episodes"], 3)
            for item in items:
                item["id"] = "rename" + item["id"]
                item["kind"] = "changed"
                if item["split"] == "test":
                    item["winner"] = -1
                    item["frames"] = motion(-1)
            write(items)
            second = train_file(path, root/"b", epochs=2)
            self.assertEqual(report["history"], second["history"])
            model = EventNet()
            a = torch.load(root/"a"/"event_model.pt", map_location="cpu", weights_only=True)
            b = torch.load(root/"b"/"event_model.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(a["model"])
            for name in a["model"]:
                self.assertTrue(torch.equal(a["model"][name], b["model"][name]))
            self.assertFalse(a["scoreEligible"])
            predictions = (root/"a"/"predictions.jsonl").read_text().splitlines()
            self.assertEqual(len(predictions), len(items))
            self.assertEqual(json.loads(predictions[-1])["reviewReason"], "no_detections")


if __name__ == "__main__":
    unittest.main()
