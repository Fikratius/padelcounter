import unittest
from padeltracker_compare import evaluate_video
class TestCompare(unittest.TestCase):
    def test_missing_and_duplicate(self):
        labels={'images':[{'id':i+1,'file_name':f'frame_{i:06}.PNG'} for i in (0,1,3)],'categories':[{'id':1,'name':'Ball'}],'annotations':[{'image_id':1,'category_id':1,'bbox':[8,8,4,4]},{'image_id':2,'category_id':1,'bbox':[8,8,4,4]},{'image_id':2,'category_id':1,'bbox':[20,20,4,4]}]}
        result={'sampled':[0,1,2,3],'predictions':{'fixture':[{'frame':i,'x':10,'y':10} for i in range(4)]}}
        r=evaluate_video(labels,result,'fixture',4)
        self.assertEqual(r['missingSampledFrames'],[2]);self.assertEqual(r['ambiguousSampledFrames'],[1]);self.assertEqual(r['eligibleSampledFrames'],2)
        m=r['metrics']['fixture'];self.assertEqual(m['excludedPredictions'],2);self.assertEqual(m['thresholds'][2]['matched'],1);self.assertIsNone(m['thresholds'][2]['precision'])
        result['predictions']['fixture'].append({'frame':0,'x':10,'y':10})
        with self.assertRaises(ValueError):evaluate_video(labels,result,'fixture',4)
if __name__=='__main__':unittest.main()
