"""Separate arrival and warm-up from an inferred opening service formation.

Experimental on the same four camera measurements as plai_rig_sparse.
Only enter warm-up after observing a lone player near the net before the
others arrive. A clip already in progress passes through by default.
A formation is a visual cue, never proof of a legal serve or match start.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

from . import rig_input
from .plai_display import Display
from .plai_rig_judge import write
from .plai_rig_sparse import judge as baseline
from .plai_rig_stop import release
from .plai_rig_recoil import merge


def formation(people):
    """A back player with a forward partner, and a separate receiving pair."""
    if len(people) != 4:
        return
    for side in (-1, 1):
        pair = sorted((abs(y-10), x) for s, x, y in people if s == side)
        receivers = [x for s, x, y in people if s != side]
        if (len(pair) == 2 and pair[0][0] < 3.5 and pair[1][0] > 6.5
                and abs(pair[0][1]-pair[1][1]) > 1.8 and abs(receivers[0]-receivers[1]) > 1.8):
            return side


class Opening:
    def __init__(self):
        self.phase = 'waiting'
        self.solo = self.streak = 0
        self.side = self.armed = None

    def observe(self, people, ready):
        if self.phase == 'waiting':
            if len(people) > 1:
                self.phase = 'in_progress'
            elif people and abs(people[0][2]-10) < 3.5:
                self.solo += 1
                if self.solo >= 6:
                    self.phase = 'arrival'
            else:
                self.solo = 0
        elif self.phase == 'arrival':
            side = formation(people)
            self.streak = self.streak+1 if side and side == self.side else int(bool(side))
            self.side = side
            if self.streak >= 5:
                self.phase = 'armed'
                self.armed = ready

    def accept(self, event):
        if self.phase == 'waiting':
            self.phase = 'in_progress'
        return self.phase == 'in_progress' or (self.phase == 'armed' and event['start'] >= self.armed)


def gate(optical, calls):
    """Inspect 5 Hz player packets only through each decision's publication."""
    state = Opening()
    accepted, held = [], []
    with optical.open() as source:
        packets = (q['players'] for q in map(json.loads, source) if 'players' in q)
        packet = next(packets, None)
        for event in calls:
            while packet and packet['readyAt'] <= event['availableAt']:
                people = [(p['side'], *p['xy']) for p in packet['players'] if p['observed']]
                state.observe(people, packet['readyAt'])
                packet = next(packets, None)
            (accepted if state.accept(event) else held).append(event)
    return accepted, held, state


def publish(optical, root, output):
    prior = json.loads((root/'summary.json').read_bytes())
    raw = (root/'events.jsonl').read_bytes()
    if hashlib.sha256(raw).hexdigest() != prior['forecastSha256']:
        raise ValueError('Inconsistent predictions')
    quick = release(root/'quick/baseline/baseline')
    previous = list(map(json.loads, raw.splitlines()))
    events, held, opening = gate(optical, merge(previous, quick))
    if hashlib.sha256(optical.read_bytes()).hexdigest() != prior['opticalSha256']:
        raise ValueError('Inconsistent camera stream')
    display = Display(golden=True, change_ends=False)
    scores = [display.push(q['availableAt'], q['side']) for q in events]
    delay = [q['availableAt']-q['t'] for q in events]
    result = dict(schema='quartet-opening-v1', simulated=rig_input.simulated(), scoreEligible=False,
                  opticalSha256=prior['opticalSha256'], previousSha256=prior['forecastSha256'],
                  phase=opening.phase, armedAt=opening.armed, held=len(held), events=len(events),
                  stopReleases=sum(bool(e.get('uniqueStop')) for e in events),
                  calls=Counter(e['evidence'] for e in events), displayStatus=display.snapshot()['status'],
                  medianDelaySeconds=median(delay) if delay else None,
                  underTwoSeconds=sum(t < 2-1e-7 for t in delay),
                  heldSha256=write(output/'held.jsonl', held),
                  forecastSha256=write(output/'events.jsonl', events),
                  displaySha256=write(output/'score.jsonl', scores))
    (output/'summary.json').write_text(json.dumps(result, indent=2))
    return result


def judge(optical, training, output):
    output.mkdir(parents=True, exist_ok=False)
    root = output/'sparse'
    baseline(optical, training, root)
    return publish(optical, root, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('optical', 'training', 'output'):
        parser.add_argument(key, type=Path)
    print(json.dumps(judge(**vars(parser.parse_args())), indent=2))
