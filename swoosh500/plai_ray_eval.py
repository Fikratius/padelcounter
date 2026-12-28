"""Post-replay diagnostic only. Distances compare with a synthetic renderer.

First run python -m swoosh500.plai_ray_range optical.jsonl > range.jsonl
Then run python -m swoosh500.plai_ray_eval optical.jsonl range.jsonl scene.json --mode direct

direct uses position index i at i/30 s, without the source recording PTS offset.
interpolated uses the original 50 Hz pari.sample_ball rendering clock.
The caller must supply the scene that actually produced this optical recording.
Replay checks the entire forecast against the optical stream before reading any
scene positions. Use the same numerical environment as for the forecast.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .plai_ray_range import EPS, LAG, RangeTracker, _pair, _sample


def _replay(optical, predictions, mode):
    """Verify the sealed forecast and build an independent single-frame baseline."""
    source_hash, forecast_hash = sha256(), sha256()
    tracker = RangeTracker()
    pair, output = {}, {}
    count = 0
    with optical.open('rb') as src, predictions.open('rb') as saved:
        raw = src.readline()
        source_hash.update(raw)
        header = json.loads(raw)
        start, fps = header['start'], header['fps']
        if (header['schema'] != 'swoosh-rays-v1'
                or (mode == 'direct' and (fps != 30 or start != 0))
                or (mode == 'interpolated' and fps != 50)):
            raise ValueError('Incompatible renderer clock')
        for i, raw in enumerate(src):
            source_hash.update(raw)
            p = json.loads(raw)
            if not abs(p['t'] - (start+i/fps)) < 1.e-6:
                raise ValueError('Discontinuous renderer clock')
            count += 1
            for q in tracker.push(p):
                line = saved.readline()
                if not line or json.loads(line) != q:
                    raise ValueError('Saved forecast does not match optical replay')
                forecast_hash.update(line)
                output[round((q['t']-start)*fps)] = q
            rays = p['candidates']
            if (len(rays) == 2 and rays[0]['side'] == rays[1]['side']
                    and rays[0]['camera'] != rays[1]['camera']
                    and p['readyAt'] - p['t'] <= LAG + EPS):
                q = _pair(_sample(p['t'], rays))
                if q:
                    pair[i] = q
        if not count or saved.read():
            raise ValueError('Empty recording or additional forecast data')
    hashes = dict(optical=source_hash.hexdigest(), forecast=forecast_hash.hexdigest())
    return start, fps, count, pair, output, hashes


def _rendered(scene, mode, start, fps, count):
    if (scene.get('source') != 'PLAI' or scene.get('synthetic') is not True
            or scene.get('physicalCapture') is not False or scene.get('scoreEligible') is not False):
        raise ValueError('Expected synthetic PLAI scene only')
    rows = scene['positions']
    if mode == 'direct':
        if len(rows) < count:
            raise ValueError('Too few rendered source frames')
        points = [p for _, p in rows[:count]]
    else:
        from benchmark.twin.pari import sample_ball
        times = start + np.arange(count)/fps
        if start < scene['start'] or times[-1] >= scene['end']:
            raise ValueError('Replay outside supplied scene')
        points = sample_ball(rows, times)
    # Unrendered frames have no reference position. Do not score them as hits.
    xyz = np.array([[np.nan]*3 if p is None else p for p in points], float)
    if xyz.shape != (count, 3) or np.isfinite(xyz).all(axis=1).sum() != sum(
            p is not None for p in points):
        raise ValueError('Malformed renderer position')
    return xyz


def _quantiles(errors):
    if not len(errors):
        return None
    median, p90 = np.quantile(errors, [.5, .9]).round(5)
    return dict(median=float(median), p90=float(p90))


def _metrics(rows, xyz, fps):
    good = [i for i in rows if np.isfinite(xyz[i]).all()]
    result = dict(estimates=len(rows), matched=len(good), noRenderedBall=len(rows)-len(good))
    if not good:
        return result
    predicted = np.array([rows[i]['xyz'] for i in good])
    delta = predicted-xyz[good]
    distance = np.linalg.norm(delta, axis=1)
    result.update(error3dM=_quantiles(distance), errorYM=_quantiles(abs(delta[:, 1])),
                  within35cm=int((distance <= .35).sum()), within50cm=int((distance <= .5).sum()),
                  correctSide=int(((predicted[:, 1]-10)*(xyz[good, 1]-10) > 0).sum()))
    # A centred difference needs a continuous reference on both sides of i.
    # At a contact this describes average motion, not instantaneous velocity.
    valid = np.array([i for i in good if rows[i]['velocity'] is not None and
                      2 <= i < len(xyz)-2 and np.isfinite(xyz[i-2:i+3]).all()], int)
    if len(valid):
        reference = (xyz[valid+2]-xyz[valid-2])*(fps/4)
        estimates = np.array([rows[i]['velocity'] for i in valid])
        signs = np.array([rows[i]['travelSign'] or 0 for i in valid])
        result['velocity'] = dict(matched=len(valid), centredSpanSeconds=4/fps,
                                  errorMps=_quantiles(np.linalg.norm(estimates-reference, axis=1)),
                                  directions=int(np.count_nonzero(signs)),
                                  correctDirections=int((signs*reference[:, 1] > 0).sum()))
    return result


def evaluate(optical, predictions, scene, mode):
    if mode not in ('direct', 'interpolated'):
        raise ValueError('Unknown renderer mode')
    start, fps, count, pair, output, hashes = _replay(optical, predictions, mode)
    raw = scene.read_bytes()
    hashes['scene'] = sha256(raw).hexdigest()
    xyz = _rendered(json.loads(raw), mode, start, fps, count)

    def report(rows):
        return _metrics(rows, xyz, fps)

    return dict(reference='synthetic_render_only', physicalCapture=False, scoreEligible=False,
                sha256=hashes, mode=mode, start=start, fps=fps, frames=count,
                renderedFrames=int(np.isfinite(xyz).all(axis=1).sum()),
                maxLagSeconds=round(max((q['readyAt']-q['t'] for q in output.values()), default=0.), 7),
                strictPair=report(pair), tracker=report(output),
                sharedPair=report({i: q for i, q in pair.items() if i in output}),
                sharedTracker=report({i: q for i, q in output.items() if i in pair}),
                additional=report({i: q for i, q in output.items() if i not in pair}),
                flight=report({i: q for i, q in output.items() if q['method'] == 'flight'}),
                monoTarget=report({i: q for i, q in output.items() if len(q['observationIds']) == 1}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('optical', 'predictions', 'scene'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--mode', required=True, choices=('direct', 'interpolated'))
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2, allow_nan=False))
