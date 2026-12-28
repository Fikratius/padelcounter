"""Synthetic camera sequences only. No replay annotations."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .plai_rig_exchange import Bearing, Tape, before_feed, diagonal, publish, repeated, second


def tape(rows, through=9):
    t = Tape.__new__(Tape)
    t.times = [i/30 for i in range(round(30*through)+1)]
    t.ready = [at+.2 for at in t.times]
    t.rows = sorted(rows, key=lambda p:p.t)
    t.stamps = [p.t for p in t.rows]
    return t


class ExchangeTests(unittest.TestCase):
    def drive(self, side=-1, line=1):
        return [Bearing(1., side, 16, 2, 6, 1.8*line, 1.),
                Bearing(1.1, side, 14, 9, 5, 1.3*line, 1.3),
                Bearing(1.4, side, 10, 13, 2, .5*line, 1.2)] + [
                    Bearing(1.7+.1*i, -side, -12, h, 5, -1.1, z)
                    for i,(h,z) in enumerate(((13,1.9),(4,1.1),(-7,.1),(-2,.5),(2,.9),(10,1.6)))]

    def test_no_crossback_on_both_halves(self):
        for side, winner in ((-1,'near'),(1,'far')):
            rows = self.drive(side)
            call = diagonal(tape(rows),rows[2])
            self.assertEqual(call['side'], winner)
            self.assertEqual(call['t'], rows[-1].t)
            self.assertGreaterEqual(call['availableAt']-call['t'],1.7)
            self.assertFalse(call['scoreEligible'] or call['confirmed'])

    def test_drop_alone_or_wrong_box_is_not_play(self):
        rows = self.drive(line=-1)
        self.assertIsNone(diagonal(tape(rows),rows[2]))
        rows = self.drive()
        rows[-1] = replace(rows[-1],pitch=0)
        self.assertIsNone(diagonal(tape(rows),rows[2]))

    def test_unsettled_or_later_return(self):
        rows = self.drive()
        self.assertIsNone(diagonal(tape(rows,through=3.1),rows[2]))
        more = [Bearing(2.8+i*.04,-1,10,15) for i in range(6)]
        self.assertIsNone(diagonal(tape(rows+more),rows[2]))
        late = [replace(p,t=p.t+3) for p in more]
        self.assertEqual(diagonal(tape(rows),rows[2]),diagonal(tape(rows+late),rows[2]))

    def test_repeat_must_be_known_at_original_publication(self):
        opening = [Bearing(1.+.07*i,-1,15,20-i*4,4,1,.1) for i in range(8)]
        setup = [Bearing(5.+.04*i,1,12,-5.+abs(i-5),7,2,.1) for i in range(11)]
        flight = [Bearing(5.7+.05*i,1,12-i,10,4.-.5*i,1,1.4-.09*i) for i in range(7)]
        rows = opening+setup+flight
        event = dict(evidence='lost_flight',halves=2,depthTicks=20,height=.4,half=1,
                     start=1.,t=3.,availableAt=6.4)
        retry = repeated(tape(rows),event)
        self.assertEqual(second(tape(rows),*retry)['side'],'near')
        self.assertIsNone(repeated(tape(rows), dict(event,availableAt=5.5)))
        self.assertIsNone(repeated(tape(rows), dict(event,halves=4)))
        changed = [replace(p,lateral=-1.) for p in setup]
        self.assertIsNone(repeated(tape(opening+changed+flight),event))
        self.assertIsNone(second(tape(rows+[Bearing(6.5,-1,5,-6)]),*retry))
        self.assertIsNone(second(tape(rows,through=6.2),*retry))

    def test_floor_turns_before_feed(self):
        def contact(t,s):
            return [Bearing(t+i/20,s,10,-9+2*abs(i),4.,.7,.1+abs(i)*.2)
                    for i in range(-5,6)]
        earlier = contact(2.,1)+contact(3.,1)
        feed = [Bearing(3.7+.05*i,1,11,21) for i in range(5)]
        last = contact(5.,-1)
        event = dict(start=1.,t=5.,side='far',evidence='low_after_return',availableAt=7.)
        self.assertIsNone(before_feed(tape(earlier+last),event))
        self.assertIsNone(before_feed(tape(feed+last),event))
        revised = before_feed(tape(earlier+feed+last),event)
        self.assertEqual((revised['t'],revised['side']), (3.,'near'))
        self.assertEqual(revised['availableAt'],7.)

    def test_new_input_requires_matching_journal(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            (p/'events.jsonl').write_bytes(b'')
            prior = dict(schema='quartet-opening-v1',scoreEligible=False,
                         forecastSha256=hashlib.sha256(b'not the same').hexdigest())
            (p/'summary.json').write_text(json.dumps(prior))
            with self.assertRaisesRegex(ValueError,'matching'):
                publish(p/'rays',p,p)
