"""Portable, causal proposals of serve preparation. Standard library only."""
from collections import deque
import json
import math
from pathlib import Path

FEATURES = ('partner_depth', 'partner_depth_deviation', 'server_depth',
            'receiver_shallow', 'receiver_deep', 'receiver_width',
            'receiver_midpoint_offset', 'formation_depth_gap')
WEIGHTS = Path(__file__).with_name('weights.json')


def geometry(players):
    """Four unordered foot locations in metres on a 10 x 20 court."""
    if not isinstance(players, (list, tuple)) or len(players) != 4:
        return None
    halves = [[], []]
    for p in players:
        if not isinstance(p, (list, tuple)) or len(p) != 2 or not all(
                type(v) in (int, float) and math.isfinite(v) for v in p):
            return None
        x, y = p
        if not (0 <= x <= 10 and 0 <= y <= 20) or y == 10:
            return None
        halves[int(y > 10)].append((abs(y - 10), x))
    if any(len(h) != 2 for h in halves):
        return None
    for half in halves:
        half.sort()
    # The team with one player closer to the net is a proposed serving team.
    # Neither the absolute court end nor the player IDs enter the model.
    if halves[0][0][0] == halves[1][0][0]:
        return None
    attack, receive = sorted(halves, key=lambda h: h[0][0])
    front, deep = (p[0] for p in attack)
    (near, x1), (far, x2) = receive
    return (front, abs(front - 4), deep, near, far, abs(x2 - x1),
            abs(x1 + x2 - 10) / 2, min(deep, near) - front)


def confidence(features, model):
    if features is None:
        return 0.0
    logit = model['bias'] + sum(a * b for a, b in zip(features, model['weights'], strict=True))
    return 1 / (1 + math.exp(-max(-40, min(40, logit))))


class ServeProposer:
    """Call once for each 30 Hz tick. Send None during a dropout."""
    def __init__(self, model=None):
        self.model = json.loads(WEIGHTS.read_text()) if model is None else model
        if (self.model['schema'] != 'serve-proposal-v1' or self.model['fps'] != 30
                or self.model['features'] != list(FEATURES)):
            raise ValueError('incompatible model')
        self.recent = deque(maxlen=self.model['history'])
        self.silent = 0
        self.armed = True

    def push(self, players):
        return self._advance(confidence(geometry(players), self.model))

    def _advance(self, value):
        # Immediate causal decision after sustained support. A prolonged
        # formation yields one proposal until support drops below threshold.
        self.recent.append(value)
        self.silent = max(0, self.silent - 1)
        supported = value >= self.model['threshold']
        if not supported:
            self.armed = True
        if (not supported or not self.armed or self.silent or len(self.recent) < self.model['history']
                or min(self.recent) < self.model['threshold']):
            return None
        self.armed = False
        self.silent = self.model['cooldown']
        return {'kind': 'serve_window_candidate', 'strength': min(self.recent),
                'scoreEligible': False, 'confirmed': False}


if __name__ == '__main__':
    import sys
    proposer = ServeProposer()
    for index, line in enumerate(sys.stdin):
        event = proposer.push(json.loads(line))
        if event:
            print(json.dumps({'tick': index, **event}))
