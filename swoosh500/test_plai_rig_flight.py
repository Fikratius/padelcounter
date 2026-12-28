"""Ball-only decisions from synthetic bearings without annotated matches."""
from dataclasses import replace
import unittest

from .plai_rig_exchange import Bearing
from .plai_rig_flight import decide, glass, hypothesis
from .test_plai_rig_exchange import tape


class FlightTests(unittest.TestCase):
    def arc(self,v):
        times = [i/30 for i in range(11)]
        return [Bearing(t,1,0,0,2+t*15,0,1.9+v*t-4.905*t*t) for t in times]

    def test_projected_height_at_the_back_wall(self):
        drive = self.arc(1.)
        self.assertTrue(glass(drive))
        self.assertFalse(glass(self.arc(-2.)))
        self.assertFalse(glass(drive[:7]))
        self.assertFalse(glass([replace(p,depth=6.) for p in drive]))
        self.assertFalse(glass([replace(p,height=p.height+(-1)**j)
                                for j,p in enumerate(drive)]))

    def test_deep_projection_needs_stereo(self):
        flight = self.arc(1.)
        self.assertEqual(hypothesis(flight)[1],'possible_back_glass')
        self.assertIsNone(hypothesis([replace(p,depth=float('nan')) for p in flight]))
        self.assertIsNone(hypothesis(flight+[replace(flight[-1],t=2.)]))

    def test_opposite_side_and_quiet_clock(self):
        drive = self.arc(1.)
        self.assertFalse(decide(tape(drive,through=1.9)))
        for side in [-1,1]:
            data = [replace(p,side=side) for p in drive]
            result = decide(tape(data))
            self.assertEqual(len(result),1)
            self.assertEqual(result[0]['side'],'far' if side==1 else 'near')
            self.assertGreaterEqual(result[0]['availableAt'],data[-1].t+1.75)
            self.assertFalse(result[0]['scoreEligible'])
            self.assertEqual(result,decide(tape(data+[Bearing(4,1,10,25)])))
            self.assertFalse(decide(tape(data+[Bearing(1+i*.04,-side,2,15) for i in range(8)])))

    def test_visible_return_vetoes_split(self):
        drive = self.arc(1.)
        more = [Bearing(.08+i*.03,-1,20,3) for i in range(4)]
        self.assertIsNone(hypothesis(sorted(drive+more,key=lambda p:p.t)))
