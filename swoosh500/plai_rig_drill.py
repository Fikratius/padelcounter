"""Fixed, continuous synthetic rally series. This is not a PLAI recording."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmark.twin.physics import make_episode
from benchmark.twin.render import render_episode
from .plai_quartet import FILES, digest
from .plai_rig_eval import assess, _sealed


def series(validation=False):
    fps = 50
    seed = 39408 if validation else 29307
    rng = np.random.default_rng(seed)
    xyz, feet, events, labels = [], [], [], []
    # Prespecified contiguous seeds. Do not skip failed calls or regenerate.
    for i, kind in enumerate(('double_bounce', 'volley', 'lob', 'smash') * 5):
        clip = make_episode((94000 if validation else 93000)+i, kind, fps)
        idle = int(rng.uniform(4, 7)*fps)
        start = feet[-1] if feet else clip['feet'][0]
        feet.extend(np.linspace(start, clip['feet'][0], idle, endpoint=False).tolist())
        xyz.extend([None]*idle)
        offset = len(xyz)
        decisive = clip['events'][clip['terminal']]
        assert decisive['kind'] == 'floor' and clip['winner'] == -decisive['side']
        labels.append(dict(t=offset/fps+decisive['t'], kind='point', confidence='high',
                           side='near' if clip['winner'] < 0 else 'far'))
        xyz.extend(clip['xyz'])
        feet.extend(clip['feet'])
        for e in clip['events']:
            events.append(dict(e, t=e['t']+offset/fps, frame=e['frame']+offset))
    xyz.extend([None]*(5*fps))
    feet.extend([feet[-1]]*(5*fps))
    return (dict(seed=seed, fps=fps, xyz=xyz, feet=feet, events=events, kind='continuous',
                 winner=None, physicalCapture=False, synthetic=True, scoreEligible=False),
            dict(bounds=[0, len(xyz)/fps], labels=labels))


def render(root, validation):
    scene, labels = series(validation)
    root.mkdir(parents=True, exist_ok=False)
    render_episode(root/'private', scene, mount=1, width=1280, workers=4)
    out = root/'pixels'
    out.mkdir()
    for name in FILES:
        (out/name).hardlink_to(root/'private'/name)
    (root/'private'/'reference.json').write_text(json.dumps(labels))
    (root/'render.json').write_text(json.dumps({k: digest(out/k) for k in FILES}, indent=2))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--evaluate', nargs=2, metavar=('EVENTS', 'SHA256'))
    cli.add_argument('--validation', action='store_true', help='Second fixed, independent seed block')
    args = cli.parse_args()
    if args.evaluate:
        path, sha = args.evaluate
        calls = _sealed(Path(path), sha)
        expected = json.loads((args.root/'private'/'reference.json').read_text())
        if expected != series(args.validation)[1]:
            raise ValueError('Reference is not the specified series')
        print(json.dumps(dict(synthetic=True, forecastSha256=sha, **assess(calls, expected)), indent=2))
    else:
        render(args.root, args.validation)
