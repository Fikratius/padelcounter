"""Optional service and fence checks for provisional PLAI end-view calls.

The service box projection is approximate. A single flight without evidence
of a return is ambiguous: an ace or a double fault is possible. Withheld
events are archived for review. This does not certify a running score.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .plai_close import motion, observations, QUIET
from .plai_contacts import window
from .plai_from_video import DELAY, digest, ledger
from .plai_interruptions import revise
from .plai_reaction import write
from .plai_terminal_review import checked


def fence_turn(points, t):
    """Require an abrupt change in lateral velocity near a projected fence."""
    tail = window(points, t-.2, t+.6)
    if len(tail) < 8:
        return False
    dt, dx, dy = np.diff(tail, axis=0).T
    vx = dx/(30*dt)
    for k in range(3, len(vx)-2):
        group = slice(k-3, k+3)
        if (np.max(dt[group]) > .075 or np.max(np.abs(dy[group])) > 12
                or np.max(np.abs(vx[group])) > 10):
            continue
        if abs(np.median(vx[k-3:k])-np.median(vx[k:k+3])) > 2.5:
            return True
    return False


def service_risk(part, t, contacts):
    """One directed flight, no observed return and a questionable landing."""
    if len(part) < 24:
        return 'sparse_activity'
    y = part[:, 2]
    deep = y[(y > 176) | (y < 108)] > 150
    changes = np.count_nonzero(deep[1:] != deep[:-1])
    if not changes:
        return 'single_half'
    if changes >= 2 or t-part[0, 0] > 4.:
        return None
    # Use the first sustained flight, with a dead zone near the centre line.
    start = float(np.median(part[:4, 1]))
    serving_near = bool(deep[0])
    receiving = 'far' if serving_near else 'near'
    landings = [b for b in contacts if b['bounceSide'] == receiving
                and part[0, 0] < b['t'] <= t+.1]
    if not landings:
        if t-part[0, 0] < 2.5:
            return 'short_unreturned'
        return None
    first = landings[0]
    x, h = first['x'], first['y']
    if serving_near:
        long = h < 91
    else:
        long = h+.012*(x-477) > 343
    wrong_box = abs(start-477) > 15 and (x-477)*(start-477) > 0
    if long or wrong_box:
        return 'possible_service_fault'
    return None


def select(events, pixels, bounces):
    points = observations(pixels)
    moving = motion(points)
    for event in revise(events, pixels, bounces):
        ready = event['availableAt']
        t = ready-DELAY
        # A long shot can merely project across the side line.
        if (event['evidence'] == 'far_fence_risk'
                and not fence_turn(points, event['t'])):
            event = dict(event['original'], fenceVeto=True)
        recent = window(moving, t-15., t+.00001)
        part = np.split(recent, 1+np.flatnonzero(np.diff(recent[:, 0]) > QUIET))[-1]
        contacts = [b for b in bounces if b['availableAt'] <= ready]
        reason = service_risk(part, t, contacts)
        yield event, reason


def run(source, out):
    meta = json.loads((source/'summary.json').read_text())
    if (meta['audioUsed'] is not False or meta['scoreEligible'] is not False
            or meta['role'] != 'end_view_only' or meta['physicalCapture'] is not False):
        raise ValueError('Expected provisional silent end-view output')

    def read(name):
        return checked(source/name, meta['outputs'][name])

    kept, withheld = [], []
    for item, reason in select(read('events.jsonl'), read('track.jsonl'), read('bounces.jsonl')):
        if reason:
            withheld.append(dict(item, reason=reason))
        else:
            kept.append(item)
    states = list(ledger(kept))
    out.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name, rows in [('events.jsonl', kept), ('rejected.jsonl', withheld),
                       ('ledger.jsonl', states)]:
        write(out/name, rows)
        hashes[name] = digest(out/name)
    report = dict(scoreEligible=False, scoreCertified=False, role='end_view_only',
                  sourceSummary=digest(source/'summary.json'), outputs=hashes,
                  calls=len(kept), withheld=len(withheld),
                  last=states[-1]['provisional'] if states else None)
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
