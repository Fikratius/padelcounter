from unittest import TestCase

from . import cloud_review as cloud


class ReportTests(TestCase):
    def setUp(self):
        self.sha = '0'*40
        self.run = dict(id=102,run_attempt=1,actor={'login':'Fikratius'},status='completed',
                        repository=dict(full_name=cloud.REPO,private=False),event='workflow_dispatch',
                        head_sha=self.sha,path='.github/workflows/test.yml',head_branch='main',
                        conclusion='success')
        self.rows = []
        for split in cloud.SPLITS:
            self.rows.extend([dict(stage='transfer',received_bytes=12345,split=split),
                              dict(stage='decode',frames=1000,fps=30,disputes=50,
                                   windows_with_dispute=7,split=split)])
        measure = dict(n=50,mean_px=4,median_px=3)
        self.rows.append(dict(stage='comparison',label='bidirectional_flow_proxy',
                              method='gap-association-v1',train=50,parameters=12,
                              masked_frames=2,width=480,tolerance_px=3,promoted=False,
                              before=dict(measure,correct=28),visual_only=dict(measure,correct=22),
                              after=dict(measure,correct=32),fixed_motion=8,broke_motion=4))

    def test_import_never_updates_accuracy_or_deploys(self):
        report=cloud.summarize(self.run,self.rows,self.sha)
        self.assertEqual(report['decision'],'investigate')
        self.assertEqual(report['change_pp'],8.)
        self.assertFalse(report['promoted'])
        self.assertEqual(report['full_matches'],0)
        self.assertEqual(report['human_labels'],0)

    def test_failed_or_partial_run_cannot_claim_learning(self):
        failed=dict(self.run,conclusion='failure')
        report=cloud.summarize(failed,[dict(stage='stop',reason='embed_http_302')],self.sha)
        self.assertEqual(report['reason'],'embed_http_302')
        self.assertNotIn('scores',report)
        for invalid in [self.rows[:-1],self.rows[1:],self.rows+self.rows,
                        self.rows[:-1]+[dict(self.rows[-1],promoted=True)],
                        self.rows[:-1]+[dict(self.rows[-1],fixed_motion=42)]]:
            with self.assertRaises(ValueError):
                cloud.summarize(self.run,invalid,self.sha)

    def test_unrelated_or_unpinned_workflow_rejected(self):
        for change in (dict(head_branch='other'),dict(head_sha='f'*40),dict(run_attempt=0),
                       dict(event='push'),dict(actor={'login':'other'})):
            with self.assertRaises(ValueError):
                cloud.summarize(dict(self.run,**change),self.rows,self.sha)
