"""Convert four *videos* to the net engine's native observation stream.

Only pass a directory containing C1..C4, video.json and clock.json. The model,
detector and bearing conversion use no source positions. Intended for a CPU
simulation, with explicitly measured 30 Hz or 50 Hz packet clocks.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT/'research/plai-cloud-dec24/extended-learning/v3/v3-shadow-ball.pt'


def support(record, meta):
    """Adapt the support filter to elapsed time and normalised image scale."""
    fps = meta['fps']
    if ((meta['width'], meta['height'], fps) not in ((640, 400, 30), (1280, 800, 50))
            or record['fps'] != fps or record.get('id') != 'pixels'
            or record.get('scoreEligible') is not False or record.get('supportFilter')
            or record.get('mount') != meta['mount']):
        raise ValueError('Incompatible camera detections')
    frames = np.array(record['frames'], dtype=float)
    if frames.shape != (meta['count'], 4, 3) or not np.isfinite(frames).all():
        raise ValueError('Invalid camera packet')
    p = frames[:, :, 2]
    if (np.any((p < 0) | (p > 1)) or np.any(abs(frames[:, :, :2][p > 0]-.5) > .5)):
        raise ValueError('Invalid sensor range')
    xy = frames[:, :, :2]*[1280, 800]
    keep = p >= .95
    for n in range(1, int(.08*fps)+1):
        delta = np.linalg.norm(xy[n:]-xy[:-n], axis=2)
        keep[n:] |= (p[:-n] >= .90) & (delta >= .7) & (delta <= 4000*n/fps)
    frames[(p > 0) & ~keep] = (-1., -1., 0.)
    return dict(record, frames=frames.tolist(), supportFilter='past-normalised-v1')


def pixels(root, output, start=0.):
    files = {'C1.mp4', 'C2.mp4', 'C3.mp4', 'C4.mp4', 'video.json', 'clock.json'}
    if root.name != 'pixels' or set(p.name for p in root.iterdir()) != files:
        raise ValueError('Expected isolated four-camera directory')
    if not np.isfinite(start) or start < 0 or output.exists():
        raise ValueError('Expected a new output and valid start time')
    output.mkdir(parents=True)
    (output/'pixels').mkdir()
    for key in ('clock.json', 'video.json'):
        (output/'pixels'/key).hardlink_to(root/key)
    cnn, raw, feet = output/'cnn.jsonl', output/'raw.jsonl', output/'feet.json'
    subprocess.run([sys.executable, '-m', 'benchmark.twin.long_match', root, WEIGHTS,
                    cnn, feet, '--workers', '4'], check=True)
    subprocess.run([sys.executable, '-m', 'benchmark.twin.reacquire', root, cnn, raw], check=True)
    record = support(json.loads(raw.read_text()), json.loads((root/'video.json').read_text()))
    (output/'tracks.jsonl').write_text(json.dumps(record, allow_nan=False))
    with (output/'optical.jsonl').open('xb') as stream:
        subprocess.run(['node', ROOT/'benchmark/twin/net-stream.js', output, str(start),
                        '1', '0', 'masked-rig'], stdout=stream, check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--start', type=float, default=0.)
    pixels(**vars(p.parse_args()))
