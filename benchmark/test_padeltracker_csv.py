import tempfile,unittest
from pathlib import Path
from padeltracker_csv import convert
class TestCSV(unittest.TestCase):
    def test_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'p.csv';p.write_text('Frame,Visibility,X,Y\n0,1,100,200\n1,0,0,0\n')
            q=convert(p,name='tracknet',sampled=[10,11],frame_offset=10,scale_x=2.,scale_y=2.)
            self.assertEqual(q['predictions']['tracknet'],[{'frame':10,'x':200.,'y':400.}])
            with self.assertRaises(ValueError):convert(p,name='tracknet',sampled=[0,1,2])
if __name__=='__main__':unittest.main()
