import unittest
from mono_stereo import assemble
def h(first,last,cp):
    return dict(observations=[dict(frame=i,t=i/50,source=dict(monoIndexA=0,monoIndexB=0,gopro_frame=i,xyz=[4,5+i*.2,1.]),confirmed=False) for i in range(first,last+1)],score=last-first+1,start=first/50,end=last/50,center=0,coef=[4,5,1,0,10,0],reprojectionMean=.5,chainPair=cp)
class Tests(unittest.TestCase):
    def test_chain_gate(self):
        a,b=h(0,9,['a','b']),h(6,15,['a','c'])
        old,_=assemble([a,b])
        new,_=assemble([a,b],require_chain=True)
        self.assertEqual(len(old[0]['observations']),16)
        self.assertEqual(len(new[0]['observations']),10)
    def test_same_chain(self):
        a,b=h(0,9,['a','b']),h(6,15,['a','b'])
        new,_=assemble([a,b],require_chain=True)
        self.assertEqual(len(new[0]['observations']),16)
if __name__=='__main__':unittest.main()
