import unittest
from point_failure_analyzer import analyze,counts,bottleneck
class TestAnalyzer(unittest.TestCase):
    def test_layers(self):
        for c,expected in [([False,[],[]],'02_no_source_reconstruction'),([True,[],[]],'03_no_virtual_observation'),([True,['a'],[]],'03_no_selected_track'),([True,['a'],['x']],'04_no_contact_candidate')]:
            row=dict(sourcePresent=c[0],cameras=c[1],selectedIds=c[2])
            self.assertEqual(bottleneck(counts([row]),[]),expected)
    def test_reference_separation(self):
        f=dict(frame=0,t=0,sourcePresent=True,cameras=['a'],selectedIds=['x'])
        ref=dict(rows=[dict(id=1,start=0,end=1,outcome=None)])
        r=analyze(ref,[f],[],{})
        self.assertEqual(r['historicalWinners'],0)
        self.assertEqual(r['rows'][0]['anchorKind'],'author_interval_end_not_verified_terminal')
if __name__=='__main__':unittest.main()
