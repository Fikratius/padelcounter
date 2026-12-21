"""Estimate the outcome of an already segmented rally using detector tracks only.

One JSONL row per episode: id, split, fps, mount, winner, frames[T,4,3].
Channels C1 C2 see through the mesh. C3 C4 look directly at the other half.
Detection triples are normalized [u,v,confidence], missing is [-1,-1,0].
Labels use sign(y-10) or null for a non-award. No official score is written.
"""
import argparse
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


SPLITS = ("train", "val", "test")
CLASSES = (-1, 1, None)
WINDOW = 64
THRESHOLD = .60
SCHEMA = "swoosh-twin-event-v1"


def prepare(frames, fps, window=WINDOW):
    """Fixed history ending on a measured sample. Never pad with clip length."""
    if fps not in (50, 100) or not isinstance(window, int) or window < 8:
        raise ValueError("expected 50/100 FPS and a window >= 8")
    a = np.asarray(frames, dtype=np.float32)
    if a.shape == (0,):
        return None, "no_detections"
    if a.ndim != 3 or a.shape[1:] != (4, 3) or not np.isfinite(a).all():
        raise ValueError("expected finite T x 4 x 3 detector samples")
    missing = (a == [-1, -1, 0]).all(-1)
    valid = (a >= 0).all(-1) & (a <= 1).all(-1) & (a[..., 2] > 0)
    if not (missing | valid).all():
        raise ValueError("invalid normalized detections or missing sentinel")
    hits = np.flatnonzero(valid.any(axis=1))
    if not hits.size:
        return None, "no_detections"
    # Trailing detection-free frames can expose a simulator's pause template.
    # The model receives neither the frame index nor the duration of this tail.
    a = a[:hits[-1]+1][::-1][::int(fps // 50)][:window][::-1]
    if len(a) < window:
        return None, "insufficient_history"
    if (a[..., 2] > 0).any(-1).sum() < 4:
        return None, "sparse_evidence"
    return torch.from_numpy(a.copy()), None


@dataclass
class Episode:
    key: str
    mount: int
    winner: int | None
    samples: torch.Tensor | None
    rejected: str | None

    @property
    def target(self):
        # The class is relative to the pair. Mount never enters the network.
        return (-self.mount, self.mount, None).index(self.winner)


def read_splits(path, window=WINDOW):
    groups = {k: [] for k in SPLITS}
    seen = set()
    with Path(path).open(encoding="utf-8") as src:
        for i, line in enumerate(src, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["id"]
            if not isinstance(key, (str, int)) or not str(key).strip() or str(key) in seen:
                raise ValueError(f"duplicate or missing episode id at line {i}")
            seen.add(str(key))
            split, mount, winner = row["split"], row["mount"], row["winner"]
            if split not in groups or isinstance(mount, bool) or mount not in (-1, 1):
                raise ValueError(f"invalid split or mount at line {i}")
            if isinstance(winner, bool) or winner not in CLASSES:
                raise ValueError(f"invalid winner at line {i}")
            x, reason = prepare(row["frames"], row["fps"], window)
            groups[split].append(Episode(str(key), mount, winner, x, reason))
    if not all(groups.values()):
        raise ValueError("need disjoint train, val and test episode splits")
    return groups


class EventNet(nn.Module):
    """Shared camera and half-court encoders. Swapping pairs swaps side logits."""

    def __init__(self):
        super().__init__()
        self.camera = nn.Sequential(
            nn.Conv1d(6, 12, 5, padding=2), nn.SiLU(),
            nn.Conv1d(12, 12, 3, padding=1), nn.SiLU(),
        )
        self.pair = nn.Sequential(
            nn.Conv1d(24, 16, 5, padding=2), nn.SiLU(), nn.AvgPool1d(2),
            nn.Conv1d(16, 16, 5, dilation=2, padding=4), nn.SiLU(),
        )
        self.side = nn.Sequential(nn.Linear(96, 16), nn.SiLU(), nn.Linear(16, 1))
        self.review = nn.Sequential(nn.Linear(96, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, tracks):
        # tracks[B, T, 4, 3] contains only measured u,v,prob. No inferred
        # velocity across missing samples, even if the detector reacquires.
        b, t = tracks.shape[:2]
        p = tracks[..., 2:]
        visible = (p > 0).to(p.dtype)
        xy = (tracks[..., :2] * 2 - 1) * visible
        velocity = (xy[:, 1:] - xy[:, :-1]) * visible[:, 1:] * visible[:, :-1]
        velocity = F.pad(velocity, (0, 0, 0, 0, 1, 0))
        channels = torch.cat((xy, p, visible, (velocity * 5).clamp(-1, 1)), dim=-1)
        enc = self.camera(channels.permute(0, 2, 3, 1).reshape(4*b, 6, t))
        pair = self.pair(enc.reshape(2*b, 24, t))
        # Last-quarter pooling keeps the actual ending distinct from older play.
        pool = torch.cat((pair.mean(-1), pair.amax(-1), pair[..., -(t//8):].mean(-1)), dim=1)
        pair = pool.reshape(b, 2, 48)
        logits = self.side(torch.cat((pair, pair.flip(1)), dim=-1)).squeeze(-1)
        invariant = torch.cat((pair.mean(1), (pair[:, 0] - pair[:, 1]).abs()), dim=1)
        return torch.cat((logits, self.review(invariant)), dim=1)


def pack(episodes):
    valid = [e for e in episodes if e.samples is not None]
    if not valid:
        raise ValueError("no usable train or validation windows, inspect detector support")
    return torch.stack([e.samples for e in valid]), torch.tensor([e.target for e in valid])


def fit(train, val, seed, epochs):
    if epochs <= 0:
        raise ValueError("positive epoch count required")
    x, y = pack(train)
    vx, vy = pack(val)
    torch.manual_seed(seed)
    net = EventNet()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.005)
    best = None
    history = []
    for epoch in range(1, epochs+1):
        net.train()
        train_sum = 0.
        for batch in torch.randperm(len(x)).split(16):
            samples = x[batch].clone()
            # Simulate one camera loss, keeping at least four observed frames.
            if torch.rand(()) < .3:
                drop = torch.randint(4, ()).item()
                samples[:, :, drop] = samples.new_tensor([-1., -1., 0.])
                empty = (samples[..., 2] > 0).any(-1).sum(-1) < 4
                samples[empty] = x[batch[empty]]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(samples), y[batch], label_smoothing=.05)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.)
            optimizer.step()
            train_sum += loss.item() * len(batch)
        net.eval()
        with torch.no_grad():
            validation = F.cross_entropy(net(vx), vy).item()
        history.append(dict(epoch=epoch, train_loss=train_sum/len(x), val_loss=validation))
        if best is None or validation < best[0]:
            best = (validation, epoch, copy.deepcopy(net.state_dict()))
        if epoch - best[1] >= 12:
            break
    net.load_state_dict(best[2])
    return net.eval(), best[1], history


@torch.inference_mode()
def decide(net, x, mount, rejected=None, threshold=THRESHOLD):
    if mount not in (-1, 1) or not .5 <= threshold <= 1:
        raise ValueError("invalid mount or decision threshold")
    answer = dict(confirmed=False, scoreEligible=False, winner=None, rawWinner=None,
                  reviewReason=rejected, probabilities=None)
    if x is None:
        return answer
    probs = net(x[None]).softmax(1)[0].tolist()
    sides = (-mount, mount, None)
    label = sides[int(np.argmax(probs))]
    answer["probabilities"] = {str(s) if s else "review": p for s, p in zip(sides, probs)}
    answer["rawWinner"] = label
    if label is None:
        answer["reviewReason"] = "model_review"
    elif max(probs) < threshold:
        answer["reviewReason"] = "low_confidence"
    else:
        answer["winner"] = label
    return answer


def predict(net, frames, mount, fps, window=WINDOW, threshold=THRESHOLD):
    x, rejected = prepare(frames, fps, window)
    return decide(net, x, mount, rejected, threshold)


def metrics(truth, predicted):
    # Rows are ground truth, columns are predictions. Include review-only
    # episodes in denominators, even when no ball could be recovered.
    m = np.zeros((3, 3), dtype=int)
    for a, b in zip(truth, predicted, strict=True):
        m[CLASSES.index(a), CLASSES.index(b)] += 1
    correct_points = int(m[0, 0] + m[1, 1])
    points, awards = int(m[:2].sum()), int(m[:, :2].sum())
    support = m.sum(1) > 0
    return dict(order=list(CLASSES), confusion=m.tolist(), episodes=len(truth),
                three_way_accuracy=float(np.trace(m)/len(truth)),
                balanced_accuracy=float((m.diagonal()[support]/m.sum(1)[support]).mean()),
                scorable_points=points, correct_points=correct_points, proposed_points=awards,
                correct_fraction_of_points=correct_points/points if points else None,
                precision_when_proposed=correct_points/awards if awards else None,
                coverage_on_points=int(m[:2, :2].sum())/points if points else None,
                false_awards_on_review=int(m[2, :2].sum()), reviews=int(m[:, 2].sum()))


def last_pair(e):
    if e.samples is None:
        return None
    left, right = e.samples[-1, :, 2].reshape(2, 2).amax(-1).tolist()
    return None if left == right else (e.mount if left > right else -e.mount)


def train_file(path, out, window=WINDOW, threshold=THRESHOLD, seed=231, epochs=60):
    if not .5 <= threshold <= 1:
        raise ValueError("decision threshold must be between 0.5 and 1")
    if Path(path).resolve() in {(Path(out) / f).resolve() for f in
                                ("event_model.pt", "predictions.jsonl", "metrics.json")}:
        raise ValueError("output must not overwrite detector input")
    torch.set_num_threads(2)
    groups = read_splits(path, window)
    net, best_epoch, history = fit(groups["train"], groups["val"], seed, epochs)
    majority = max(CLASSES, key=[e.winner for e in groups["train"]].count)
    report = dict(schema=SCHEMA, estimatedOnly=True, scoreEligible=False, confirmed=False,
                  evaluation="presegmented_episodes", sample_hz=50,
                  selection="minimum_validation_loss_on_supported_windows",
                  input_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                  history=history, best_epoch=best_epoch, seed=seed, window=window,
                  threshold=threshold, training_majority=majority, splits={})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(schema=SCHEMA, model=net.state_dict(), window=window, threshold=threshold,
                    class_order=["mesh", "direct", "review"], scoreEligible=False),
               out / "event_model.pt")
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for name, items in groups.items():
            decisions = []
            rejected = {}
            for e in items:
                d = decide(net, e.samples, e.mount, e.rejected, threshold)
                decisions.append(d)
                if e.rejected:
                    rejected[e.rejected] = rejected.get(e.rejected, 0) + 1
                print(json.dumps(dict(id=e.key, split=name, **d), allow_nan=False), file=f)
            truth = [e.winner for e in items]
            report["splits"][name] = dict(
                usable_windows=sum(e.samples is not None for e in items), rejected=rejected,
                decision=metrics(truth, [d["winner"] for d in decisions]),
                argmax=metrics(truth, [d["rawWinner"] for d in decisions]),
                majority=metrics(truth, [majority]*len(items)),
                opposite_last_pair=metrics(truth, [last_pair(e) for e in items]),
                always_review=metrics(truth, [None]*len(items)))
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=231)
    config = vars(parser.parse_args())
    result = train_file(config.pop("jsonl"), **config)
    print("Selected epoch", result["best_epoch"])
    for name, split in result["splits"].items():
        print(name, "usable", split["usable_windows"], "decision", split["decision"])
