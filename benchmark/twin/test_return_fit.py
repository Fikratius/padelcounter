"""Synthetic tests of return reconstruction, independent of match footage."""
import json
import unittest
import numpy as np
from .physics import G, R, _advance, _q
from .return_fit import refine
from .serve_fit import project


def _observations(truth, start, *, rear=False):
    """Project exact positions into the two pixel grids used by court_video."""
    ts = [start + i/30 for i in range(len(truth))]
    scene = dict(start=start, end=start+len(ts)/30, positions=[[t,None] for t in ts])
    pixels = dict(mask=[0,0,.301,.235], featureWidth=960, rows=[], rear=[])
    for t,point in zip(ts, truth):
        low, high = [], []
        if point is not None:
            u,v = project(point)
            if rear:
                high.append([2*u,2*v,128,20])
            else:
                low.append([u,v,17,116,88,100])
        pixels['rows'].append([t,[],[],low])
        pixels['rear'].append([t,high])
    return scene,pixels


def _rear_truth():
    # Two floor contacts, separated by a 600 ms free flight. Construct
    # measurable approach and departure branches with energy loss at impact.
    drag = .23
    flight = .6
    q = _q(flight, drag)
    first = (3.4,17.65,R)
    outgoing = np.array([1.37,-1.9,G*(flight-q)/(q*drag)])
    incoming = outgoing / [.89,.89,-.71]
    second, arrival = _advance(first,outgoing,flight,drag)
    departure = np.array(arrival)*[.87,.87,-.73]
    return ([None,None] +
            [_advance(first,incoming,i/30,drag)[0] for i in range(-3,0)] +
            [_advance(first,outgoing,i/30,drag)[0] for i in range(19)] +
            [_advance(second,departure,i/30,drag)[0] for i in range(1,4)] +
            [None,None])


def _turn_truth(contact, v1, v2, prefix=12, suffix=10):
    return [_advance(contact,v1 if i<=0 else v2,i/30,.23)[0]
            for i in range(-prefix,suffix+1)]


class ReturnFitTest(unittest.TestCase):
    def test_two_bounces_independent_of_clock_and_score(self):
        truth = _rear_truth()
        previous = None
        for start,score in [(0.,'15-30'),(280.5,'40-0'),(7314.25,None)]:
            scene,raw = _observations(truth,start,rear=True)
            # Add conflicting distractors outside the masked optical channels.
            raw.update(scoreboard=score, audio=[[start+.5,2523]], winner=score)
            recovered,log = refine(scene,[],[],raw=raw)
            self.assertEqual([r['kind'] for r in log],['rear_floor_pair'])
            self.assertEqual(log[0]['count'],len(truth)-4)
            self.assertEqual(log[0]['added'],len(truth)-4)
            self.assertEqual(log[0]['start'],start+2/30)
            self.assertEqual(log[0]['end'],start+(len(truth)-3)/30)
            self.assertFalse(any(p is not None for t,p in scene['positions']))
            self.assertEqual(json.loads(json.dumps(log)),log)
            self.assertEqual(set(recovered),set(scene))
            for (_,point),actual in zip(recovered['positions'],truth):
                if actual is None:
                    self.assertIsNone(point)
                else:
                    np.testing.assert_allclose(point,actual,atol=.025)
            xyz = [p for t,p in recovered['positions'] if p is not None]
            if previous is not None:
                np.testing.assert_allclose(xyz,previous,atol=1e-8)
            previous = xyz

    def test_no_bridge_across_missing_rear_pixels_or_unresolved_turn(self):
        for hole in [slice(11,17),slice(22,None),slice(None,5)]:
            truth = _rear_truth()
            truth[hole] = [None]*len(truth[hole])
            scene,raw = _observations(truth,1.,rear=True)
            self.assertEqual(refine(scene,[],[],raw=raw),(scene,[]))

    def test_overlapping_serve_blocks_entire_recovery(self):
        scene,raw = _observations(_rear_truth(),2.,rear=True)
        a,b = scene['positions'][9][0],scene['positions'][16][0]
        scene['positions'][12][1] = [4.1,7.2,1.3]
        original = json.loads(json.dumps(scene))
        self.assertEqual(refine(scene,[],[],raw=raw,protected=[(a,b)]),(original,[]))
        self.assertEqual(scene,original)

    def test_protected_neighbour_survives_jump_filter(self):
        scene,raw = _observations(_rear_truth(),2.,rear=True)
        t = scene['positions'][1][0]
        original = [6.8,2.1,1.27]
        scene['positions'][1][1] = original
        out,log = refine(scene,[],[],raw=raw,protected=[(t,t)])
        self.assertEqual(log[0]['removed'],0)
        self.assertEqual(out['positions'][1],[t,original])
        cleaned,log = refine(scene,[],[],raw=raw)
        self.assertEqual(log[0]['removed'],1)
        self.assertIsNone(cleaned['positions'][1][1])

    def test_mask_and_time_mismatch(self):
        scene,raw = _observations(_rear_truth(),5.,rear=True)
        with self.assertRaises(ValueError):
            refine(scene,[],[],raw=dict(raw,mask=[0,0,0,0]))
        with self.assertRaises(ValueError):
            refine(scene,[],[],raw=dict(raw,rows=raw['rows'][1:]))
        with self.assertRaises(ValueError):
            refine(dict(scene,positions=scene['positions'][::-1]),[],[],raw=raw)
        self.assertEqual(refine(scene,[],[]),(scene,[]))

    def test_net_requires_approach_and_drop(self):
        q = _q(.30,.23)
        vz = (R-.65+G*(.30-q)/.23)/q
        truth = _turn_truth((3.2,10+R,.65),(2.,-10.,-4.),(.3,.18,vz),
                            prefix=12,suffix=9)+[None]*6
        scene,raw = _observations(truth,8.)
        out,log = refine(scene,[],[],raw=raw)
        self.assertEqual([r['kind'] for r in log],['approach_drop'])
        for (t,p),actual in zip(out['positions'],truth):
            if p is not None:
                self.assertGreaterEqual(p[1],10+R-1e-6)
                np.testing.assert_allclose(p,actual,atol=.25)
        for hole in [slice(None,11),slice(13,None)]:
            masked = truth.copy()
            masked[hole] = [None]*len(masked[hole])
            scene,raw = _observations(masked,8.)
            self.assertEqual(refine(scene,[],[],raw=raw),(scene,[]))

    def test_near_floor_and_lateral_turns(self):
        for kind,point,v1,v2 in [
                ('court_turn',(5.8,5.5,R),(3.8,-8.,-6.),(2.6,-5.7,4.2)),
                ('side_turn',(R,6.1,.78),(-5.3,-9.6,-4.1),(3.8,-3.3,-2.))]:
            with self.subTest(kind=kind):
                truth = _turn_truth(point,v1,v2,prefix=12,suffix=6)
                scene,raw = _observations(truth,1.)
                track = [[t,*cs[0][:2],116,88] for t,_,_,cs in raw['rows'][:13]]
                out,log = refine(scene,[track],[],raw=raw)
                self.assertEqual([r['kind'] for r in log],[kind])
                self.assertGreater(log[0]['count'],13)
                np.testing.assert_allclose(out['positions'][12][1],point,atol=.18)
                for row in raw['rows'][13:]:
                    row[3] = []
                self.assertEqual(refine(scene,[track],[],raw=raw),(scene,[]))


if __name__ == '__main__':
    unittest.main()
