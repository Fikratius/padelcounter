from dataclasses import replace
from unittest.mock import patch

from .plai_rig_exchange import Bearing, Tape
from .plai_service_ball import filter_handling


def check(rows, kind, **kw):
    tape = object.__new__(Tape)
    tape.rows = rows
    tape.stamps = [p.t for p in rows]
    tape.times = tape.stamps + [rows[-1].t + 2]
    tape.ready = [t + 0.2 for t in tape.times]
    event = dict(
        evidence=kind, start=rows[0].t, t=rows[-1].t, availableAt=tape.ready[-1], **kw
    )
    return filter_handling(tape, None, [event], [])[1]


def test_partner_tosses():
    def arc(t, k):
        return [
            Bearing(
                t + i / 20, -1, k * (15 + i), 15 + 9 * i, 3 - 0.25 * i, k, 1.4 + 0.1 * i
            )
            for i in range(3)
        ]

    for sign in (-1, 1):
        rows = arc(0, sign) + arc(1, -sign) + arc(2, sign)
        assert check(rows, "interrupted_return")
        assert not check(rows, "interrupted_return", confirmed=True)
        assert not check(rows[:-3] + arc(2, -sign), "interrupted_return")
        assert not check(
            rows[:6] + [replace(p, side=1) for p in rows[6:]], "interrupted_return"
        )


def test_service_reset():
    rows = [Bearing(0.1 * i, 1, 0, 15) for i in range(3)] + [
        Bearing(t, -1, -30, -4, 6 - i * 0.1, -3, h)
        for i, (t, h) in enumerate(((0.4, 0.4), (0.45, 0.3), (0.5, 0.4), (0.8, 0.1)))
    ]

    def people(depth):
        return [
            {"side": s, "xy": [x, y]}
            for s, x, y in ((1, 3, 12), (1, 7, 10 + depth), (-1, 3, 2), (-1, 7, 2))
        ]

    poses = [
        (t, people(d))
        for a, d in [(-0.5, 8), (0.2, 6), (2.3, 8)]
        for t in (a, a + 0.2, a + 0.4)
    ]

    def removed(x):
        return check(x, "angular_double_bounce", firstTurn=0.45, monoTarget=True)

    with patch(__package__ + ".plai_service_ball._players", return_value=poses):
        assert removed(rows)
        assert not removed(rows[:4] + [replace(rows[4], height=0.04)] + rows[5:])
    with patch(__package__ + ".plai_service_ball._players", return_value=poses[:-3]):
        assert not removed(rows)
