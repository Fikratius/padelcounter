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


def detect(optical):
    with optical.open() as stream:
        head = json.loads(next(stream))
        if head["fps"] not in (30, 50) or head["nearTeam"] != 0:
            raise ValueError("Invalid player clock or starting pair")
        return list(walks(map(json.loads, stream)))


def walks(rows):
    recent = deque()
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
        if formed:
            deep = t
            if waiting is not None and t - waiting > 0.6 and not edge:
                release = ready
                yield release
                deep = -math.inf
                waiting = None
                recent.clear()
