import unittest
from swoosh500.scoreboard_fields import decode,FIELDS
class Test(unittest.TestCase):
    def test_decode(self):
        layout={f:[i*20,0,20,20] for i,f in enumerate(FIELDS)}
        tokens=[dict(text=v,confidence=95,box=[i*20,0,10,10]) for i,v in enumerate(['0','0','2','3','40','AD'])]
        self.assertEqual(decode([dict(t=0,tokens=tokens)],layout)[0]['state'],((0,0),(2,3),('40','AD')))
        self.assertIsNone(decode([dict(t=0,tokens=tokens[:-1])],layout)[0]['state'])
