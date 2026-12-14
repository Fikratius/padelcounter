import unittest
from serve_incoming_guard import guard
class Guard(unittest.TestCase):
    def test_return(self):
        a=[dict(t=1+i*.04,xyz=[4,13-i*.5,1.3],track='a') for i in range(5)]
        b=[dict(t=1.65+i*.04,xyz=[3,5-i*.45,1.],track='b') for i in range(5)]
        e=dict(t=1.85,side=-1,serverXY=[3,2.4])
        self.assertEqual(guard(e,a+b,[p['t'] for p in a+b])['status'],'incoming_live_rally_alternative')
        self.assertEqual(guard(e,b,[p['t'] for p in b])['status'],'no_supported_incoming_alternative')
        c=[dict(p,xyz=[p['xyz'][0],p['xyz'][1]+i,1.]) for i,p in enumerate(b)]
        self.assertEqual(guard(e,a+c,[p['t'] for p in a+c])['status'],'no_supported_incoming_alternative')
if __name__=='__main__':unittest.main()
