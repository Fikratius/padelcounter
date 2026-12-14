import unittest
from direct_pair_beam import beam
from anchored_pair_export import compatible,accept
from player_attachment_audit import foot_context,attached

def p(i,foot=0,shift=0):
    return dict(frame=i,gopro_frame=i+10,a=[100+i,200],b=[300+i,400],xyz=[3+shift+i*.02,5,.20],neuralCue=1.,sep=.01,rawIndices=[0,0],footCue=foot)

class Tests(unittest.TestCase):
    def test_beam_measured_positions(self):
        rows=[(i/50,[p(i)]) for i in range(10)]
        sel,fr=beam(rows)
        self.assertEqual(len(sel),10)
        self.assertTrue(all(q is rows[i][1][0] for i,q in sel.items()))
    def test_conflicting_anchor(self):
        rows=[p(i) for i in range(10)]
        old={i:p(i) for i in (0,2,4,6,8)}
        q,c=accept(dict(paths=rows),old)
        self.assertEqual(len(q),5)
        self.assertFalse(any(x['identityCertified'] for x in q.values()))
        old[4]=p(4,shift=3.)
        q,c=accept(dict(paths=rows),old)
        self.assertEqual(len(q),0)
        self.assertFalse(compatible(p(4),old[4]))
    def test_foot_context(self):
        q=p(10);q['a']=[105,195]
        ps=dict(t=.2,players=[dict(box=[90,100,30,100],xy=q['xyz'][:2])])
        self.assertTrue(foot_context(q,ps))
        self.assertFalse(foot_context(dict(q,xyz=[3.2,5,1.]),ps))
        self.assertFalse(foot_context(q,dict(ps,t=2)))
    def test_persistent_slow_attachment(self):
        path=[p(i,foot=1) for i in range(10)]
        self.assertTrue(attached(path))
        self.assertFalse(attached(path[:3]))
        self.assertFalse(attached([dict(q,xyz=[3+i*.16,5,.2]) for i,q in enumerate(path)]))
        self.assertFalse(attached([dict(q,footCue=0) for q in path]))
if __name__=='__main__':unittest.main()
