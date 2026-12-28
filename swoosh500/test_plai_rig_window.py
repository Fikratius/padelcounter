import unittest

from .plai_rig_eval import assess
from .plai_rig_window import window


class WindowTest(unittest.TestCase):
    def setUp(self):
        self.review = dict(point_count=2, interval_seconds=[0, 40], clear_lets=[],
                           points=[dict(index=i, start=t-4, end=t, winner='near',
                                        confidence='medium-high') for i,t in [(1,10),(2,25)]],
                           other_events=[dict(time=26,type='feed')], apparent_first_faults=[16])
        self.events = [dict(t=t, availableAt=t+3, side='near', scoreEligible=False)
                       for t in (10,25)]

    def test_adjacent_feed(self):
        self.assertEqual(assess(self.events,window(self.review))['longestTimedRun'],1)
        self.assertEqual(assess(self.events,window(dict(self.review,other_events=[])))['longestTimedRun'],2)

    def test_reject_invalid_review(self):
        for data in (dict(point_count=3),dict(clear_lets=[2]),dict(other_events=[dict(type='unknown')])):
            with self.assertRaises(ValueError):
                window(dict(self.review,**data))
