import unittest
from swoosh500.scoreboard_rules import advance
class Test(unittest.TestCase):
    def test_golden(self):self.assertEqual(advance(((0,0),(2,2),('40','40')),1,golden=True),((0,0),(2,3),('0','0')))
    def test_set(self):self.assertEqual(advance(((0,0),(5,4),('40','0')),0),((1,0),(0,0),('0','0')))
    def test_tiebreak(self):self.assertEqual(advance(((0,0),(6,6),('6','5')),0),((1,0),(0,0),('0','0')))
    def test_tiebreak_deuce(self):self.assertEqual(advance(((0,0),(6,6),('6','6')),0),((0,0),(6,6),('7','6')))
