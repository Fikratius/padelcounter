"""Infer a joint walk around both posts from observed feet at 5 Hz.

Opt-in for games where partners split and pass opposite posts. A single
player retrieving a ball, a score change or a camera dropout cannot alone
change the mapping. No face, jersey, score or expected game length is used.
"""

import json
import math
from bisect import bisect_right
from collections import Counter, deque


def near_at(times, t):
    """Use the team on court at contact, including only released transitions."""
    return None if times is None else bisect_right(times, t) % 2


POLICY = "post-passage-v2"
LEGACY = "post-passage-v1"


def detect(optical, *, policy=POLICY):
    if policy not in (LEGACY, POLICY):
        raise ValueError("Unknown end-change policy")
    with optical.open() as stream:
        head = json.loads(next(stream))
        if head["fps"] not in (30, 50) or head["nearTeam"] != 0:
            raise ValueError("Invalid player clock or starting pair")
        return list(walks(map(json.loads, stream), slow=policy == POLICY))


class _Passage:
    """Bridge an empty view between two diagonal pairs of post sightings.

    During a longer walk the pair leaving through one post may disappear
    from the band before their opponents appear. Keep entry and exit
    separate. A return to the same positions is not an exchange of ends.
    """

    def __init__(self):
        self.approach = deque()
        self.arrival = Counter()
        self.inbound = set()
        self.empty_at = -math.inf
        self.last = None
        self.since = -math.inf

    def push(self, t, edge, visible, formed, deep):
        # A gap in player packets is not an observation of an empty court.
        if self.last is not None and t - self.last > 0.45:
            self.approach.clear()
            self.arrival.clear()
            self.inbound.clear()
            self.since = t
        self.last = t
        while self.approach and t - self.approach[0][0] > 6:
            self.approach.popleft()
        if (
            not visible
            and self.since <= deep
            and t - deep <= 9
            and (not self.inbound or t - self.empty_at > 12)
        ):
            self.empty_at = t
            self.arrival.clear()
            self.inbound.clear()
            past = Counter(c for _, corners in self.approach for c in corners)
            for left in (True, False):
                diagonal = ((False, left), (True, not left))
                if (
                    min(past[c] for c in diagonal) > 0
                    and sum(past[c] for c in diagonal) >= 5
                ):
                    self.inbound.add(left)
            self.approach.clear()
        self.approach.append((t, edge))
        if not self.inbound or t - self.empty_at > 12:
            return False
        self.arrival.update(edge)
        if not formed or t - self.empty_at < 3.5:
            return False
        return any(
            min(self.arrival[False, not left], self.arrival[True, left]) >= 2
            for left in self.inbound
        )


def walks(rows, *, slow=True):
    recent = deque()
    passage = _Passage()
    waiting = None
    deep = release = previous = -math.inf
    for row in rows:
        if "players" not in row:
            continue
        t = row["t"]
        packet = row["players"]
        ready = row["readyAt"]
        if not (previous < t == packet["t"] <= packet["readyAt"] <= ready <= t + 0.361):
            raise ValueError("Unreleased player observation")
        previous = t
        edge = set()
        away = []
        visible = 0
        counts = Counter()
        for p in packet["players"]:
            x, y = p["xy"]
            if (
                not 0 <= x <= 10
                or not 0 <= y <= 20
                or p["side"] not in (-1, 1)
                or (y - 10) * p["side"] <= 0
                or type(p["observed"]) is not bool
            ):
                raise ValueError("Invalid player geometry")
            if not p["observed"]:
                continue
            counts[p["side"]] += 1
            if counts[p["side"]] > 2:
                raise ValueError("Too many players")
            visible += 1
            if abs(x - 5) > 3.05 and abs(y - 10) < 3.8:
                edge.add((x > 5, y > 10))
            if abs(y - 10) > 3 and abs(x - 5) < 3.6:
                away.append(y > 10)
        formed = len(away) >= 3 and len(set(away)) == 2
        while recent and t - recent[0][0] > 4:
            recent.popleft()
        if t - release < 10:
            continue
        # Require a preceding formation, both sides of both posts, a
        # depleted centre and finally two teams back inside the court.
        recent.append((t, edge, not away and visible <= 2))
        support = Counter(q for _, sectors, _ in recent for q in sectors)
        if waiting is not None and t - waiting > 12:
            waiting = None
        if waiting is None and (
            t - deep < 8
            and any(s for _, _, s in recent)
            and len(support) == 4
            and sum(v >= 2 for v in support.values()) >= 3
        ):
            waiting = t
        crossed = slow and passage.push(t, edge, visible, formed, deep)
        if formed:
            deep = t
            if crossed or (waiting is not None and t - waiting > 0.6 and not edge):
                release = ready
                yield release
                deep = -math.inf
                waiting = None
                recent.clear()
                passage = _Passage()
