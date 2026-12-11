import unittest
from ball_metrics import evaluate

class BallMetricsTest(unittest.TestCase):
    def setUp(self):
        self.labels={"images":[{"id":i} for i in range(1,5)],"categories":[{"id":1,"name":"ball"}],"annotations":[{"image_id":1,"category_id":1,"bbox":[8,8,4,4]},{"image_id":2,"category_id":1,"bbox":[18,18,4,4]},{"image_id":3,"category_id":1,"bbox":[28,28,4,4]}]}
        self.pred={"matchId":"wpt-female","clockId":"clipped-v2","frames":[{"image_id":1,"x":10,"y":10},{"image_id":2,"x":40,"y":40},{"image_id":4,"x":5,"y":5}]}
    def run_eval(self,**kw):
        return evaluate(self.labels,self.pred,match_id="wpt-female",clock_id="clipped-v2",**kw)
    def test_partial(self):
        r=self.run_eval();self.assertEqual(r["matched"],1);self.assertEqual(r["missed"],2);self.assertIsNone(r["precision"]);self.assertEqual(r["unknownLabelPredictions"],1)
    def test_complete(self):
        r=self.run_eval(complete_labels=True);self.assertAlmostEqual(r["precision"],1/3);self.assertAlmostEqual(r["recall"],1/3);self.assertAlmostEqual(r["f1"],1/3)
    def test_clock(self):
        self.pred["clockId"]="raw";self.assertRaises(ValueError,self.run_eval)
    def test_duplicate(self):
        self.pred["frames"].append(self.pred["frames"][0]);self.assertRaises(ValueError,self.run_eval)
    def test_unknown_frame(self):
        self.pred["frames"][0]["image_id"]=9;self.assertRaises(ValueError,self.run_eval)
    def test_category(self):
        self.labels["categories"][0]["name"]="player";self.assertRaises(ValueError,self.run_eval)
    def test_empty(self):
        self.pred["frames"]=[];r=self.run_eval(complete_labels=True);self.assertEqual(r["recall"],0);self.assertEqual(r["f1"],0)

if __name__=="__main__": unittest.main()
