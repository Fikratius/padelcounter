import concurrent.futures
import tempfile
import time
import unittest
from pathlib import Path
from swoosh500 import catalog, federation

class FederationTest(unittest.TestCase):
    def test_two_providers_one_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'state.sqlite'
            db=catalog.connect(path)
            federation.init(db)
            sid=catalog.add_source(db,'manifest:synthetic')
            with db:
                db.execute("UPDATE sources SET manifest_status='ready' WHERE id=?",(sid,))
                db.execute("INSERT INTO recordings(id,source_id,process) VALUES('r',?,1)",(sid,))
                db.execute("INSERT INTO jobs(id,recording,state) VALUES('j','r','queued')")
            for p in ('modal','kaggle'):
                federation.authorize(db,p,expires=time.time()+300,jobs=2,evidence='synthetic-test',zero_overage=True)
            def claim(p):
                conn=catalog.connect(path)
                try:return p,federation.claim(conn,p,p+'-worker')
                finally:conn.close()
            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                results=list(pool.map(claim,('modal','kaggle')))
            winners=[(p,j) for p,j in results if j]
            self.assertEqual(len(winners),1)
            p,j=winners[0]
            federation.heartbeat(db,p,p+'-worker',j)
            with self.assertRaises(ValueError):
                federation.heartbeat(db,p,'wrong-worker',j)
            with db:db.execute("UPDATE recordings SET process=0 WHERE id='r'")
            with self.assertRaises(ValueError):
                federation.heartbeat(db,p,p+'-worker',j)
            db.close()

if __name__=='__main__':unittest.main()
