"""Train on one final. Read the second final only in a separate frozen evaluation."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

from predict import FEATURES, WEIGHTS, ServeProposer, confidence, geometry

ARCHIVE = '8f8e6ab3fd520c7bbeae9eff9b396265'
DIR = Path(__file__).parent
LOCK = DIR / 'freeze.json'
SPLIT = 14000
SKIP = 60


def frame(name):
    return int(re.fullmatch(r'frame_(\d+)\.png', name, re.I)[1])


def load(archive, final):
    with archive.open('rb') as stream:
        if hashlib.file_digest(stream, 'md5').hexdigest() != ARCHIVE:
            raise ValueError('unexpected PadelTracker100 archive')
    with zipfile.ZipFile(archive) as z:
        root = f'2022_BCN_Final{final}_1'
        targets = {}
        with z.open(root + '_shots.csv') as raw:
            for r in csv.DictReader(io.TextIOWrapper(raw), delimiter=';'):
                idx = frame(r['file_name'])
                if idx in targets or r['has_shot'] not in ('0', '1'):
                    raise ValueError('invalid shot row')
                targets[idx] = r['category'].strip().lower() if r['has_shot'] == '1' else '0'
        # Collapse repeated homography rows by filename, never concatenate
        # their players or fill missing rows from adjacent annotations.
        positions = {}
        with z.open(root + '_homography.json') as raw:
            for r in json.load(raw)['homography']:
                idx = frame(r['file_name'])
                if idx not in targets or idx in positions:
                    continue
                positions[idx] = list(r['location_m'].values())
    # Disjoint labelled runs are safe if no timing tolerance can match
    # across the gap. Proposals and reference windows restart at each gap.
    clock = sorted(targets)
    if not clock or any(1 < b-a <= 30 for a,b in zip(clock, clock[1:])):
        raise ValueError('ambiguous label clock')
    return [(idx, geometry(positions.get(idx)), value) for idx, value in sorted(targets.items())]


def fit(rows):
    import numpy as np
    rows = [(x, y == 'serve') for _, x, y in rows if x is not None]
    x, y = (np.asarray(seq, dtype=float) for seq in zip(*rows))
    mean, scale = x.mean(axis=0), x.std(axis=0)
    design = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    balance = np.where(y, .5 / y.mean(), .5 / (1 - y.mean()))
    w = np.zeros(design.shape[1])
    penalty = np.diag([0] + [0.02] * len(FEATURES))
    for _ in range(30):
        p = 1 / (1 + np.exp(-np.clip(design @ w, -40, 40)))
        grad = design.T @ (balance * (p - y)) / len(x) + penalty @ w
        hessian = (design.T * (balance * p * (1 - p))) @ design / len(x) + penalty
        step = np.linalg.solve(hessian, grad)
        w -= step
        if abs(step).max() < 1e-10:
            break
    coeff = w[1:] / scale
    return dict(schema='serve-proposal-v1', fps=30, scoreEligible=False,
                source='Roberto Bada-Nerín et al., PadelTracker100 v2, FinalF, CC BY 4.0',
                doi='10.5281/zenodo.17020011', features=list(FEATURES),
                bias=round(float(w[0] - mean @ coeff), 10),
                weights=[round(float(v), 10) for v in coeff], cooldown=45)


def windows(rows):
    # Only bridge up to four explicitly annotated no-shot ticks within
    # one serve. Never cross a missing label or a different shot.
    out = []
    sep = 5
    prev = None
    for i, _, cls in rows:
        if prev != i - 1:
            sep = 5
        if cls == 'serve':
            if sep > 4:
                out.append([i, i])
            else:
                out[-1][1] = i
            sep = 0
        else:
            sep = sep + 1 if cls == '0' else 5
        prev = i
    return out


def proposals(rows, model, method="trained"):
    out, prev = [], None
    for i, x, _ in rows:
        if prev is None or prev != i - 1:
            stream = ServeProposer(model)
        if method == 'serviceLine':
            value = float(x is not None and 2.5 <= x[0] <= 5.5 and min(x[2],x[3]) >= 7)
        elif method == 'geometry':
            value = float(x is not None and x[0] < 5.8 and x[2] >= 6.8 and x[3] > 5.7)
        else:
            value = confidence(x, model)
        if stream._advance(value):
            out.append(i)
        prev = i
    return out


def grade(ref, pred, tolerance):
    # Greedy one-to-one matching in time order. None means anywhere in
    # the labelled window. Integer tolerance is relative to its onset.
    hits = j = 0
    for a, b in ref:
        lo, hi = (a, b) if tolerance is None else (a - tolerance, a + tolerance)
        while j < len(pred) and pred[j] < lo:
            j += 1
        if j < len(pred) and pred[j] <= hi:
            hits += 1
            j += 1
    return dict(hits=hits, extra=len(pred)-hits, missed=len(ref)-hits,
                precision=round(hits/max(1, len(pred)), 5), recall=round(hits/max(1, len(ref)), 5),
                f1=round(2*hits/max(1, len(ref)+len(pred)), 5))


def summary(rows, model):
    ref = windows(rows)
    result = dict(rows=len(rows), usable=sum(x is not None for _, x, _ in rows),
                  serveFrames=sum(c == 'serve' for _, _, c in rows), windows=len(ref),
                  first=rows[0][0], last=rows[-1][0])
    for label in ('geometry', 'serviceLine', 'trained'):
        pred = proposals(rows, model, label)
        result[label] = dict(proposals=len(pred), inside=grade(ref, pred, None),
                             onset100=grade(ref, pred, 3), onset200=grade(ref, pred, 6),
                             onset500=grade(ref, pred, 15))
    return result


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def fingerprints():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [WEIGHTS, DIR / 'predict.py', DIR / 'train.py']}


def train(archive):
    rows = load(archive, 'F')
    train_rows = [r for r in rows if r[0] < SPLIT]
    val = [r for r in rows if r[0] >= SPLIT + SKIP]
    model = fit(train_rows)
    grid = []
    for history in (3, 6, 9, 12):
        for candidate in range(50, 100, 5):
            model.update(history=history, threshold=candidate / 100)
            pred = proposals(val, model)
            metric = grade(windows(val), pred, 15)
            grid.append({'history': history, 'threshold': candidate / 100, 'f1': metric['f1'],
                         'precision': metric['precision'], 'recall': metric['recall']})
    best = max(grid, key=lambda r: (r['f1'], r['precision'], -r['history'], r['threshold']))
    model.update(history=best['history'], threshold=best['threshold'])
    save(WEIGHTS, model)
    save(LOCK, dict(archiveMD5=ARCHIVE, trainedOn='2022_BCN_FinalF_1', selection='onset500',
                    split=SPLIT, skipped=SKIP, grid=grid, sha256=fingerprints(),
                    train=summary(train_rows, model), validation=summary(val, model)))


def evaluate(archive):
    lock = json.loads(LOCK.read_text())
    if lock['sha256'] != fingerprints():
        raise ValueError('model or code changed since selection')
    model = json.loads(WEIGHTS.read_text())
    rows = load(archive, 'M')
    save(DIR / 'evaluation.json', dict(archiveMD5=ARCHIVE, final='2022_BCN_FinalM_1',
         sha256=lock['sha256'], result=summary(rows, model), scoreEligible=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['train', 'evaluate'])
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    (train if args.mode == 'train' else evaluate)(args.archive)
