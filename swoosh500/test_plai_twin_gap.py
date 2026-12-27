"""Exercise bounded-lag inference with synthetic camera rays, no match labels."""
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

try:
    from swoosh500 import plai_twin_gap as gap
except ModuleNotFoundError as exc:
    if exc.name != 'swoosh500':
        raise
    import plai_twin_gap as gap


def position(i):
    t = (i-10)/gap.HZ
    return np.array([5+3*t,0.2+2*t,1.5-1.7*t-4.905*t*t])


def sample(i,cam):
    origin = gap.centre_of_pair(1) + [0.,0.12*cam-0.06,0.]
    d = position(i)-origin
    return origin, d/np.linalg.norm(d)


def frame(i, cams):
    row = dict(t=i/gap.HZ, readyAt=i/gap.HZ+0.2, candidates=[])
    for cam in cams:
        o,d = sample(i,cam)
        row['candidates'].append(dict(side=1, camera=f'1:{cam}', origin=o.tolist(),
                                      direction=d.tolist(), provenance='input_ray',
                                      observationId=f'{i}/C{cam+3}', readyAt=row['readyAt']))
    return row


def run(frames):
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder)/'rays.jsonl'
        header = dict(schema='swoosh-rays-v1', fps=gap.HZ, start=0)
        source.write_text('\n'.join(json.dumps(r) for r in [header]+frames), encoding='utf8')
        _,ready,rays,ids = gap.read(source)
    pts = gap.anchors(rays)
    return list(gap.propose(pts,rays,ready,0,ids))


class GapTests(unittest.TestCase):
    def test_ballistic_bridge(self):
        frames = [frame(i,() if 8<=i<=12 else (0,1)) for i in range(24)]
        rows = run(frames)
        self.assertEqual([r['t'] for r in rows], [.16,.18,.2,.22,.24])
        for i,row in enumerate(rows,8):
            self.assertFalse(row['observed'] or row['scoreEligible'])
            self.assertEqual(row['provenance'],'bridge')
            self.assertAlmostEqual(row['readyAt']-row['t'],.36)
            self.assertIn('7/C3',row['sourceIds'])
            self.assertIn('13/C4',row['sourceIds'])
            np.testing.assert_allclose([row[k] for k in 'xyz'],position(i),atol=.0001)

    def test_never_extend_blind_or_self_support(self):
        blind = [frame(i,() if i>=8 else (0,1)) for i in range(25)]
        self.assertEqual(run(blind),[])
        mono = [frame(i,(0,) if i>=8 else (0,1)) for i in range(25)]
        rows = run(mono)
        self.assertEqual([r['t'] for r in rows],[.16,.18,.20])
        self.assertEqual({r['provenance'] for r in rows},{'trailing_mono'})
        self.assertIn('10/C3',rows[2]['sourceIds'])
        self.assertNotIn('9/C3',rows[2]['sourceIds'])

    def test_bad_bearing_or_opposite_stereo(self):
        pts = {(1,i):position(i) for i in [6,7,8,9,11,12,13,14]}
        o,_ = sample(10,0)
        bad = {(1,10):{0:(o,np.array([0.,0.,1.]))}}
        self.assertIsNone(gap.fit((1,10),pts,bad))
        pts[-1,10] = np.array([-2.,0.,1.])
        self.assertIsNone(gap.fit((1,10),pts,{}))

    def test_long_gap_or_file_end(self):
        self.assertEqual(run([frame(i,() if 8<=i<=14 else (0,1)) for i in range(25)]),[])
        self.assertEqual(run([frame(i,() if i==10 else (0,1)) for i in range(18)]),[])

    def test_late_ray_latency_and_future_invariance(self):
        frames = [frame(i,() if i==10 else (0,1)) for i in range(26)]
        frames[11]['candidates'][0]['readyAt'] = 0.8
        out = run(frames)
        self.assertEqual(out[0]['readyAt'],.8)
        self.assertEqual(out,run(frames[:19]))

    def test_time_and_mount_validation(self):
        with self.assertRaises(ValueError):
            run([frame(0,()),frame(2,())])
        malformed = frame(0,(0,1))
        malformed['candidates'][0]['origin'][2] += .2
        with self.assertRaises(ValueError):
            run([malformed])


if __name__=='__main__':
    unittest.main()
