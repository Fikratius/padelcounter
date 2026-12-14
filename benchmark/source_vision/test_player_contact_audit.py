import unittest
from player_contact_audit import context
class TestContext(unittest.TestCase):
    def test_proximity_is_not_contact(self):
        e=dict(t=1,xyz=[1,2,1.8])
        r=dict(t=1,players=[dict(xy=[1,2],side=-1,persistentId='p',conditionalTeam=0)])
        q=context(e,[r])
        self.assertEqual(q['players'][0]['distance'],0)
        self.assertIsNone(q['lastHitter'])
        self.assertFalse(q['contactConfirmed'])
        self.assertEqual(context(e,[dict(r,t=2)])['status'],'stale_player_sample')
if __name__=='__main__':unittest.main()
