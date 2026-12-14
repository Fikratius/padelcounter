import unittest
from selective_replay import choose
def doc(id,tracks,offset=0):
    return dict(id=id,variant='moderate',split='a',offset=offset,tracks=tracks)
class Tests(unittest.TestCase):
    def test_select_whole(self):
        p=[doc(1,[1]),doc(2,[])];r=[doc(1,[2]),doc(2,[3])]
        q=choose(p,r)
        self.assertEqual([x['tracks'] for x in q],[[1],[3]])
        self.assertEqual([x['selectedMode'] for x in q],['selected','reserve'])
    def test_clock(self):
        self.assertRaises(ValueError,choose,[doc(1,[])],[doc(1,[2],.01)])
if __name__=='__main__':unittest.main()
