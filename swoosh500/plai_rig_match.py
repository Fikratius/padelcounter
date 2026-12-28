"""Independent, fixed-end virtual match. Only pixels/ is a sensor input.

Generate once, then run plai_rig_pixels on pixels/ and plai_rig_judge on
its optical.jsonl. Only after freezing events.jsonl run this module again
with --evaluate EVENTS SHA256. This is a synthetic stress test, not PLAI.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from benchmark.twin.physics import make_episode
from benchmark.twin.render import render_episode
from .plai_quartet import FILES, digest
from .plai_rig_eval import assess, _sealed

FIRST = 95100
FPS = 30
ORDER = (2, 0, 3, 1)  # Far side serves first. Fixed ends and player IDs.
KINDS = ('double_bounce', 'lob', 'volley', 'smash', 'net', 'glass', 'side_wall',
         'serve_fault', 'let')
WEIGHTS = (.23, .20, .15, .15, .05, .04, .04, .10, .04)


class Match:
    """Reference rules independent of the judge's provisional display."""
    def __init__(self):
        self.points = [0, 0]
        self.games = [0, 0]
        self.sets = [0, 0]
        self.results = []
        self.turn = 0
        self.second = False

    def service(self):
        count = sum(self.points)
        advance = (count+1)//2 if self.games == [6, 6] else 0
        server = ORDER[(self.turn+advance) % 4]
        # From the near end the player's right is image right.
        right = (server < 2) != bool(count % 2)
        return server, right

    def add(self, kind, winner):
        if max(self.sets) == 2:
            raise ValueError('Match already finished')
        if kind == 'let':
            return None
        if kind == 'serve_fault':
            if not self.second:
                self.second = True
                return None
            winner = 1 if self.service()[0] < 2 else -1
        if winner not in (-1, 1):
            raise ValueError('Missing winner')
        self.second = False
        i = int(winner > 0)
        self.points[i] += 1
        tie = self.games == [6, 6]
        if ((tie and self.points[i] >= 7 and self.points[i]-self.points[1-i] >= 2)
                or (not tie and self.points[i] == 4)):
            self.points = [0, 0]
            self.games[i] += 1
            self.turn += 1
            if tie or (self.games[i] >= 6 and self.games[i]-self.games[1-i] >= 2):
                self.results.append(self.games)
                self.games = [0, 0]
                self.sets[i] += 1
        return ('near', 'far')[i]


def orient(clip, server, right):
    """Reflect the entire play to the required service box, preserving winner physics."""
    serve = next(e for e in clip['events'] if e['kind'] == 'serve')
    sx = (serve['xyz'][0] > 5) != right
    sy = (serve['side'] < 0) != (server < 2)
    scale = np.array([-1 if sx else 1, -1 if sy else 1, 1])
    shift = np.array([10 if sx else 0, 20 if sy else 0, 0])
    xyz = np.asarray(clip['xyz'])*scale + shift
    feet = np.asarray(clip['feet'])*scale[:2] + shift[:2]
    players = [None]*4
    # Assign by receiver position, not by shot type (also works for lets).
    for i in range(4):
        if i//2 == serve['player']//2:
            players[i] = server if i == serve['player'] else server ^ 1
        else:
            players[i] = (2 if server < 2 else 0) + int(feet[0, i, 0] > 5)
    if sorted(players) != [0, 1, 2, 3]:
        raise ValueError('Invalid receiver formation')
    feet = feet[:, np.argsort(players)]
    for e in clip['events']:
        e['xyz'] = (np.asarray(e['xyz'])*scale+shift).tolist()
        if sy:
            e['side'] *= -1
        if e['player'] is not None:
            e['player'] = players[e['player']]
    winner = clip['winner']
    if sy and winner:
        winner *= -1
    # Sample the same physical timebase. Never upsample across attempts.
    at = np.arange(1+(len(xyz)-1)*FPS//100)*100/FPS
    lo = np.floor(at).astype(int)
    hi = np.ceil(at).astype(int)
    fraction = (at-lo)[:, None]
    xyz = xyz[lo]+(xyz[hi]-xyz[lo])*fraction
    feet = feet[lo]+(feet[hi]-feet[lo])*fraction[:, :, None]
    return xyz, feet, winner


def series():
    kinds, gaps = (np.random.default_rng([FIRST, i]) for i in (1, 2))
    score = Match()
    xyz, feet, events, labels = [], [], [], []
    while max(score.sets) != 2:
        kind = str(kinds.choice(KINDS, p=WEIGHTS))
        seed = FIRST+len(labels)
        clip = make_episode(seed, kind, 100)
        server, right = score.service()
        path, actors, winner = orient(clip, server, right)
        side = score.add(kind, winner)
        idle = int(gaps.uniform(3., 4.5)*FPS)
        initial = feet[-1] if feet else actors[0]
        feet.extend(np.linspace(initial, actors[0], idle, endpoint=False).tolist())
        xyz.extend([None]*idle)
        offset = len(xyz)
        end = clip['events'][clip['terminal']]
        label = 'point' if side else 'let' if kind == 'let' else 'first_fault'
        labels.append(dict(kind=label, side=side, t=offset/FPS+end['t'], confidence='high',
                           seed=seed, play=kind, server=server, right=right))
        for e in clip['events']:
            events.append(dict(e, t=offset/FPS+e['t'], frame=offset+round(e['t']*FPS)))
        xyz.extend(path.tolist())
        feet.extend(actors.tolist())
    xyz.extend([None]*(8*FPS))
    feet.extend([feet[-1]]*(8*FPS))
    return (dict(seed=FIRST, fps=FPS, xyz=xyz, feet=feet, events=events, kind='continuous',
                 winner=None, physicalCapture=False, synthetic=True, scoreEligible=False),
            dict(bounds=[0, len(xyz)/FPS], labels=labels, sets=score.results))


def render(root):
    scene, labels = series()
    root.mkdir(parents=True, exist_ok=False)
    render_episode(root/'private', scene, mount=1, width=640, workers=4)
    out = root/'pixels'
    out.mkdir()
    for name in FILES:
        (out/name).hardlink_to(root/'private'/name)
    (root/'private'/'reference.json').write_text(json.dumps(labels))
    (root/'render.json').write_text(json.dumps({k: digest(out/k) for k in FILES}, indent=2))


def evaluate(root, path, sha):
    calls = _sealed(path, sha)
    expected = json.loads((root/'private'/'reference.json').read_text())
    if expected != series()[1]:
        raise ValueError('Reference mismatch')
    stats = assess(calls, expected)
    return dict(synthetic=True, physicalCapture=False, scoreEligible=False,
                forecastSha256=sha, seconds=expected['bounds'][1], sets=expected['sets'],
                attempts=Counter(r['play'] for r in expected['labels']), **stats)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--evaluate', nargs=2, metavar=('EVENTS', 'SHA256'))
    args = cli.parse_args()
    if args.evaluate:
        path, sha = args.evaluate
        print(json.dumps(evaluate(args.root, Path(path), sha), indent=2))
    else:
        render(args.root)
