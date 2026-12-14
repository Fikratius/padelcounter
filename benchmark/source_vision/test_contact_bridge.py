import unittest
from test_continuous_track import event
from contact_bridge import bridges
from continuous_track import surface_contacts
def split(kind):
    x=event(kind)
    a={'id':'a','observations':[dict(q,trackId='a') for q in x['observations'][:10]]}
    b={'id':'b','observations':[dict(q,trackId='b') for q in x['observations'][10:]]}
    return a,b
class Tests(unittest.TestCase):
    def test_floor_and_net(self):
        for kind in ('floor','net'):
            a,b=split(kind);q=bridges([a,b])
            self.assertEqual(len(q['accepted']),1)
            self.assertEqual(q['accepted'][0]['kind'],kind)
            self.assertFalse(q['accepted'][0]['confirmed'])
            self.assertFalse(q['accepted'][0]['identityCertified'])
    def test_no_bridge_ambiguous(self):
        a,b=split('net')
        c={'id':'c','observations':[dict(q,trackId='c') for q in b['observations']]}
        q=bridges([a,b,c])
        self.assertEqual(q['ambiguous'],2)
        self.assertFalse(q['accepted'])
    def test_no_bridge_gap_or_flythrough(self):
        a,b=split('net')
        b['observations']=[dict(q,t=q['t']+.2) for q in b['observations']]
        self.assertFalse(bridges([a,b])['accepted'])
        self.assertFalse(bridges(list(split('flythrough')))['accepted'])
    def test_mixed_id_rejected(self):
        a,b=split('net')
        self.assertFalse(surface_contacts([{'id':'a','observations':a['observations']+b['observations']}]))
if __name__=='__main__':unittest.main()
