import unittest
from event_metrics import evaluate
def doc(times,complete=True,side=-1):
    return {"matchId":"fixture","clockId":"seconds","complete":complete,"events":[{"kind":"serve","t":t,"side":side} for t in times]}
class TestMetrics(unittest.TestCase):
    def test_duplicates(self):
        r=evaluate(doc([1,4]),doc([1,1.1,4]))
        self.assertEqual(r["matched"],2);self.assertAlmostEqual(r["precision"],2/3)
    def test_partial(self):
        r=evaluate(doc([1],False),doc([1,3]))
        self.assertIsNone(r["precision"]);self.assertFalse(r["fullMatchEligible"])
    def test_side(self):
        self.assertEqual(evaluate(doc([1]),doc([1],side=1))["sideAccuracy"],0)
    def test_clock(self):
        a,b=doc([1]),doc([1]);b["clockId"]="other"
        with self.assertRaises(ValueError):evaluate(a,b)
    def test_maximum_matching(self):
        self.assertEqual(evaluate(doc([1,1.6]),doc([.6,1.1]),.5)["matched"],2)
if __name__=="__main__":unittest.main()
