import unittest
from .track_support import filtered


class TrackSupport(unittest.TestCase):
    def test_only_past_same_view_supports_a_weak_measurement(self):
        missing = [-1.,-1.,0.]
        weak, seed = [.25,.2,.51], [.20,.2,.96]
        xy = [weak,seed,weak,weak,weak,weak,weak]
        rows = [[p,weak,missing,missing] for p in xy]
        record = dict(frames=rows, mount=1, id='pixels', fps=50, scoreEligible=False)
        meta = dict(width=1280,height=800,fps=50,count=len(rows),mount=1)
        out = filtered(record,meta)
        self.assertEqual([r[0] for r in out['frames']], [missing,seed,weak,weak,weak,weak,missing])
        self.assertTrue(all(r[1]==missing for r in out['frames']))
        prefix = filtered(dict(record,frames=rows[:3]),dict(meta,count=3))
        self.assertEqual(out['frames'][:3],prefix['frames'])
        self.assertIs(out['scoreEligible'],False)
        self.assertEqual(record['frames'][0][0],weak)
        for src in (out, dict(record,scoreEligible=True),dict(record,frames=rows[:1])):
            with self.assertRaises(ValueError):
                filtered(src,meta)

    def test_spatial_jump_or_stationary_target(self):
        seq = [[.2,.2,.98],[.2,.2,.5],[.6,.2,.5]]
        data = dict(frames=[[r]*4 for r in seq], mount=1,id='pixels',fps=50,scoreEligible=False)
        meta = dict(width=1280,height=800,fps=50,count=3,mount=1)
        output = filtered(data,meta)
        self.assertEqual([r[0][2] for r in output['frames']],[.98,0,0])
