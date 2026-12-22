import unittest
from swoosh500.scoreboard_transitions import transition
class Test(unittest.TestCase):
    def test_normal(self):self.assertEqual(transition(((0,0),('0','0')),((0,0),('15','0'))),0)
    def test_deuce(self):self.assertEqual(transition(((1,1),('AD','40')),((1,1),('40','40'))),1)
    def test_game(self):self.assertEqual(transition(((1,1),('40','15')),((2,1),('0','0'))),0)
    def test_gap(self):self.assertIsNone(transition(((0,0),('0','0')),((0,0),('30','0'))))
if __name__=='__main__':unittest.main()
