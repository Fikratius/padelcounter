import tempfile, threading, unittest
from pathlib import Path
from .plai_worker import evaluate as plai
from .mht_worker import evaluate as mht
from .cloud_executor import run_batch

class Bounds(unittest.TestCase):
    def test_outside_root(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): mht({'pixels':'../escape'},threading.Event(),d)
            with self.assertRaises(ValueError): plai({'video':'../escape'},threading.Event(),d)
    def test_plai_duration(self):
        with tempfile.TemporaryDirectory() as d:
            keys=('video','pose','geometry','weights','calibration')
            for k in keys: (Path(d)/k).touch()
            job={k:k for k in keys};job.update(output='out',duration=121)
            with self.assertRaises(ValueError): plai(job,threading.Event(),d)
    def test_mht_lost_lease(self):
        with tempfile.TemporaryDirectory() as d:
            lost=threading.Event();lost.set()
            with self.assertRaises(RuntimeError): mht(dict(pixels='p',candidates='c',calibration='a',output='o'),lost,d)
    def test_queue_dispatch(self):
        class Q:
            def claim(self): return {'id':'test','stage':'mht_audit'}
            def heartbeat(self,j): return True
            def complete(self,j,r): return r=={'scoreEligible':False}
            def fail(self,j,e): return True
        self.assertEqual(run_batch(Q(),{'mht_audit':lambda j,l:{'scoreEligible':False}})['completed'],1)
