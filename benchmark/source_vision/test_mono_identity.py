import unittest
from mono_identity import chain
def fragment(name,first,last,shift=0,index=0):
    return dict(id=name,score=.9,start=first/50,end=last/50,center=0,coef=[[100+shift,200],[300,0],[0,0]],observations=[dict(frame=i,t=i/50,index=index,uv=[100+shift+6*i,200]) for i in range(first,last+1)])
class Tests(unittest.TestCase):
    def test_overlap(self):
        r=chain([fragment('a',0,9),fragment('b',6,16),fragment('c',14,22)])
        self.assertEqual(len(r['chains']),1)
        self.assertEqual(len(r['chains'][0]['observations']),23)
    def test_conflict(self):
        r=chain([fragment('a',0,9),fragment('b',6,16,shift=20,index=1)])
        self.assertEqual(len(r['chains']),2)
    def test_no_bridge_without_overlap(self):
        r=chain([fragment('a',0,9),fragment('b',10,16)])
        self.assertEqual(len(r['chains']),2)
if __name__=='__main__':unittest.main()
