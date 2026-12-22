import hashlib,json,tempfile,unittest
from pathlib import Path
from swoosh500.twin_admission import admit

class Admission(unittest.TestCase):
    def test_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); data=b'fixture'; (p/'candidates.npz').write_bytes(data)
            sha=hashlib.sha256(data).hexdigest()
            m=p/'manifest.json';m.write_text(json.dumps(dict(match_id='m1',sha256=sha,positives=1,negatives=1,trainingEligible=False)))
            r=p/'review.json';r.write_text(json.dumps(dict(match_id='m1',dataset_sha256=sha,independent_review=True,approved=True)))
            s=p/'registry.json';s.write_text(json.dumps(dict(m1='test')))
            with self.assertRaises(ValueError): admit(p,r,s)
            self.assertFalse(json.loads(m.read_text())['trainingEligible'])
            s.write_text(json.dumps(dict(m1='train')));admit(p,r,s)
            self.assertTrue(json.loads(m.read_text())['trainingEligible'])
            (p/'candidates.npz').write_bytes(b'tampered')
            with self.assertRaises(ValueError): admit(p,r,s)

if __name__=='__main__':unittest.main()
