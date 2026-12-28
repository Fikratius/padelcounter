"""Offline stress test. A clean bearing is a proxy target, never ground truth.

Inject a real older packet from the other half into short runs of otherwise
unambiguous measurements. Only the audit receives both versions. It does not
change the input, adjudicate points, or learn any parameter.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from .plai_identity import Identity
from .plai_rig_exchange import Tape


class Replay:
    def __init__(self):
        self.online = Identity()
        self.injected = Identity()
        self.older = {}
        self.previous = None
        self.index = 0
        self.counts = {"retained": 0, "switched": 0, "declined": 0}

    def observe(self, t, rays, clean):
        self.online.observe(t, rays, clean)
        if not clean:
            self.injected.observe(t, rays, clean)
            return
        p = self.previous
        if p is None or p.side != clean.side or t - p.t > 0.1:
            self.index = 0
        self.previous = clean
        self.older[clean.side] = rays
        self.index += 1
        distractor = self.older.get(-clean.side)
        # Four initial clean samples, then three consecutive conflicts.
        if not distractor or not 4 <= (self.index - 1) % 10 < 7:
            self.injected.observe(t, rays, clean)
            return
        selected = self.injected.observe(t, [*rays, *distractor], None)
        if selected is None:
            self.counts["declined"] += 1
        elif selected == clean:
            self.counts["retained"] += 1
        else:
            self.counts["switched"] += 1


def audit(optical):
    digest = sha256(optical.read_bytes()).hexdigest()
    check = Replay()
    Tape(optical, identity=check)
    if sha256(optical.read_bytes()).hexdigest() != digest:
        raise ValueError("Input changed during replay")
    return {
        "opticalSha256": digest,
        "observedConflicts": check.online.stats,
        "artificialConflicts": check.counts,
        "groundTruthIdentity": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("optical", type=Path)
    print(json.dumps(audit(parser.parse_args().optical), indent=2))
