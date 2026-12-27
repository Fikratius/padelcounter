"""Offline audit of a sealed four-camera Twin run, before and after reacquisition.

Run `python -m benchmark.twin.localization_audit TRIAL_DIR OUTPUT.json [--filtered PATH]` only
after the scorer seals its outputs. Counts refer to rendered camera frames.
A no_source false positive has no rendered target because the reconstructed
scene lacks a 3D ball at this instant. No conclusions about the real ball,
actual physical cameras or a point winner can be drawn from this metric.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

CAMERAS = ('C1', 'C2', 'C3', 'C4')


def read(path, hashes, key, seal=None):
    """Verify the exact bytes that are parsed, before any truth is loaded."""
    data = path.read_bytes()
    hashes[key] = hashlib.sha256(data).hexdigest()
    if seal is not None and hashes[key] != seal.get(key):
        raise ValueError('missing or mismatched seal for ' + key)
    return json.loads(data)


def predictions(record, meta):
    if (record.get('id') != 'pixels' or record.get('scoreEligible') is not False
            or record.get('synthetic') is not True or record.get('confirmed') is not False
            or record.get('fps') != meta['fps'] or record.get('mount') != meta['mount']):
        raise ValueError('incompatible Twin predictions')
    points = np.asarray(record['frames'], dtype=float)
    if points.shape != (meta['count'], 4, 3) or not np.isfinite(points).all():
        raise ValueError('invalid frame count or coordinates')
    positive = points[:, :, 2] > 0
    if (np.any(points[:, :, 2] < 0) or np.any(points > 1)
            or np.any(points[positive] < 0)):
        raise ValueError('invalid normalized prediction')
    return points


def measure(visible, predicted, correct, reason):
    false = predicted & ~correct
    missed = visible & ~correct
    v, p, c = (int(mask.sum()) for mask in (visible, predicted, correct))
    # A visible but badly localized detection is both a false positive and
    # a miss, consistent with benchmark.twin.train.measure.
    by_reason = Counter(reason[false & ~visible].tolist())
    by_reason['off_target'] = int((false & visible).sum())
    return dict(frames=visible.size, visible=v, predicted=p, correct=c,
                precision=c/max(1, p), recall=c/max(1, v), f1=2*c/max(1, p+v),
                falsePositive=p-c, falseNoSource=by_reason['no_source'],
                falseByReason=dict(by_reason), missed=v-c,
                missedNoPrediction=int((missed & ~predicted).sum()))


def evaluate(points, truth, meta):
    count = meta['count']
    if len(truth['channels']) != 4 or any(len(c) != count for c in truth['channels']):
        raise ValueError('unmatched projection clock')
    missing = np.array([xyz is None for xyz in truth['scene']['xyz']])
    if missing.size != count or truth['scene']['fps'] != meta['fps']:
        raise ValueError('incompatible scene')
    seen, found, reasons = [np.empty((count, 4), dtype=dtype) for dtype in (bool, bool, object)]
    predicted = points[:, :, 2] > 0
    cameras = {}
    for i, name in enumerate(CAMERAS):
        channel = truth['channels'][i]
        gt = np.asarray([row[:4] for row in channel], dtype=float)
        why = np.asarray([row[4] for row in channel], dtype=object)
        if np.any((why != 'lost') & ((why == 'no_source') != missing)):
            raise ValueError('inconsistent no_source label')
        xy = points[:, i, :2] * [meta['width'], meta['height']]
        visible = np.isfinite(gt[:, 0]) & (gt[:, 3] >= .40)
        tolerance = np.maximum(3., .55*gt[:, 2])
        distance = np.linalg.norm(xy-gt[:, :2], axis=1)
        correct = visible & predicted[:, i] & (distance <= tolerance)
        seen[:, i], found[:, i], reasons[:, i] = visible, correct, why
        cameras[name] = measure(visible, predicted[:, i], correct, why)
    # Distinct scene ticks avoid counting one ball several times when views
    # overlap. Both cameras within a single pair must match for paired support.
    def paired(mask):
        return int(((mask[:, 0] & mask[:, 1]) | (mask[:, 2] & mask[:, 3])).sum())
    ticks = dict(total=count, noSource=int(missing.sum()), visible=int(seen.any(1).sum()),
                 predicted=int(predicted.any(1).sum()), correct=int(found.any(1).sum()),
                 falseNoSource=int((missing & predicted.any(1)).sum()),
                 pairedVisible=paired(seen), pairedCorrect=paired(found))
    return dict(aggregate=measure(seen, predicted, found, reasons), cameras=cameras, ticks=ticks)


def filtered_predictions(root, folder, seal, meta, after, hashes):
    """Accept only a second sealed run that strictly preserves retained dots."""
    second = read(folder/'sealed.json', hashes, 'filtered/sealed.json')
    # Check the bytes as well as both manifests. Hardlinked videos need
    # only one streaming hash even for a full match.
    for name in ('video.json', 'clock.json', *(c+'.mp4' for c in CAMERAS)):
        key = 'pixels/'+name
        if key not in seal or second.get(key) != seal[key]:
            raise ValueError('different video seal for ' + key)
        source, copy = root/key, folder/key
        for path in ([source] if source.samefile(copy) else [source, copy]):
            with path.open('rb') as f:
                digest = hashlib.file_digest(f, 'sha256').hexdigest()
            if digest != seal[key]:
                raise ValueError('different video bytes for ' + key)
        hashes[key] = digest
    record = read(folder/'tracks.jsonl', hashes, 'filtered/tracks.jsonl',
                  {'filtered/tracks.jsonl':second.get('tracks.jsonl')})
    result = predictions(record, meta)
    changed = (result != after).any(axis=2)
    if np.any(after[:, :, 2][changed] <= 0) or np.any(result[changed] != [-1., -1., 0.]):
        raise ValueError('filter must only remove existing detections')
    return result


def audit(root, filtered=None):
    hashes = {}
    seal = read(root/'sealed.json', hashes, 'sealed.json')
    meta = read(root/'pixels/video.json', hashes, 'pixels/video.json', seal)
    if (meta.get('synthetic') is not True or meta.get('physicalCapture') is not False
            or tuple(c['name'] for c in meta['cameras']) != CAMERAS
            or min(meta['count'], meta['width'], meta['height'], meta['fps']) <= 0):
        raise ValueError('expected four ordered Twin channels')
    after = predictions(read(root/'tracks.jsonl', hashes, 'tracks.jsonl', seal), meta)
    # Older seals cover only the final track. Verify raw detections survived
    # verbatim and only the .5-confidence local measurements can be new.
    cnn_sealed = 'cnn.jsonl' in seal
    before = predictions(read(root/'cnn.jsonl', hashes, 'cnn.jsonl',
                              seal if cnn_sealed else None), meta)
    raw = before[:, :, 2] > 0
    added = ~raw & (after[:, :, 2] > 0)
    if not np.array_equal(after[raw], before[raw]) or np.any(after[:, :, 2][added] != .5):
        raise ValueError('CNN inconsistent with sealed reacquisition')
    if filtered is not None:
        supported = filtered_predictions(root, filtered, seal, meta, after, hashes)
    truth = read(root/'rendered/truth.json', hashes, 'rendered/truth.json')
    report = dict(schema='twin-localization-v1', scoreEligible=False, physicalCapture=False,
                  sha256=hashes, tracksSealed=True, cnnSealed=cnn_sealed,
                  tolerancePx='max(3, 0.55 * diameterPx)', minVisibility=.40,
                  before=evaluate(before, truth, meta), after=evaluate(after, truth, meta))
    if filtered is not None:
        report['filtered'] = evaluate(supported, truth, meta)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--filtered', type=Path, help='second sealed trial after track_support')
    args = ap.parse_args()
    result = audit(args.root, args.filtered)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    for key in ('before', 'after', 'filtered'):
        if key in result:
            print(key, result[key]['aggregate'], result[key]['ticks'])


if __name__ == '__main__':
    main()
