import json
from pathlib import Path
import tempfile
import unittest

from .binding import SCHEMA, bind, digest


class TestBinding(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        self.video = root/'source.mp4'
        self.video.write_bytes(b'file identity fixture only')
        self.sha = digest(self.video)
        self.intake = root/'receipt.json'
        self.intake.write_text(json.dumps(dict(schema=SCHEMA,files=[
            dict(sha256=self.sha,status='technical_review')])))
        self.plan = root/'plan.json'
        self.fields = dict(match_id='a',group_id='game',split='train',video_sha256=self.sha,
                           reviewed=True, rights=dict(process=True,training=True))
        self.meta = root/'manifest.json'
        data = root/'candidates.npz'
        data.write_bytes(b'test checksum')
        self.meta.write_text(json.dumps(dict(match_id='a',source='reconstructed_virtual_pixels',
            physicalCapture=False, independentGroundTruth=False,trainingEligible=False,sha256=digest(data))))

    def prepare(self, **changes):
        self.plan.write_text(json.dumps({**self.fields, **changes}))
        return bind(self.video, self.root/'private', self.intake, self.plan,'a')

    def test_bind_without_promotion(self):
        binding = self.prepare()
        binding.finish(self.root)
        updated = json.loads(self.meta.read_text())
        for k,v in self.fields.items():
            if k!='reviewed':
                self.assertEqual(updated[k],v)
        self.assertFalse(updated['trainingEligible'])
        self.assertEqual(updated['plan_sha256'],digest(self.plan))
        with self.assertRaises(ValueError):
            binding.finish(self.root)

    def test_no_assignment_before_review(self):
        for invalid in [dict(reviewed=False),dict(rights={'process':True}),
                        dict(video_sha256='a'*64),dict(match_id='wrong'),dict(split='test')]:
            with self.assertRaises(ValueError):
                self.prepare(**invalid)
        self.intake.write_text(self.intake.read_text().replace('technical_review','rejected'))
        with self.assertRaises(ValueError):
            self.prepare()

    def test_changed_source_or_export(self):
        binding = self.prepare()
        for path in [self.video,self.root/'candidates.npz']:
            original = path.read_bytes()
            path.write_bytes(original+b'x')
            with self.assertRaises(ValueError):
                binding.finish(self.root)
            self.assertNotIn('split',json.loads(self.meta.read_text()))
            path.write_bytes(original)


if __name__=='__main__':
    unittest.main()
