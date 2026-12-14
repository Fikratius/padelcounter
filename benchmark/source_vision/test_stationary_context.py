import unittest
from stationary_context import annotate,ordered
def seq():
    return [dict(frame=i,t=i/50,detections=[dict(x=80.,y=90.,confidence=.9),dict(x=10.+3*i,y=60.,confidence=.5)]) for i in range(20)]
class Tests(unittest.TestCase):
    def test_persistent_moved_to_reserve(self):
        rows=annotate(seq())
        self.assertFalse(rows[0]['detections'][0]['persistentStationary'])
        r=rows[-1]['detections']
        self.assertTrue(r[0]['persistentStationary'])
        self.assertFalse(r[1]['persistentStationary'])
        self.assertEqual(len(ordered(r)),2)
        self.assertEqual(ordered(r)[0]['confidence'],.5)
    def test_causal_prefix(self):
        r=seq();self.assertEqual(annotate(r[:12]),annotate(r)[:12])
    def test_clock(self):
        r=seq();r[10]['t']=r[9]['t'];self.assertRaises(ValueError,annotate,r)
if __name__=='__main__':unittest.main()
