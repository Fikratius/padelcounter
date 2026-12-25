import json
import unittest

from temporal import TemporalServe, LOCK, DIR, geometry, hashes, evaluate

SAMPLE = [[3,2], [7,6], [2,18], [8,19]]


def positive():
    probe = TemporalServe()
    probe.model.update(bias=12., weights=[0.]*24)
    return probe


class TestTemporal(unittest.TestCase):
    def test_sustain_and_reset(self):
        probe = positive()
        for i in range(12):
            self.assertIsNone(probe.push(i,SAMPLE))
        self.assertIsNone(probe.push(12,None))
        events = [probe.push(i,SAMPLE) for i in range(13,95)]
        self.assertEqual([i for i,r in enumerate(events) if r],[13])
        result = events[13]
        self.assertEqual(result['frame'],26)
        self.assertFalse(result['confirmed'] or result['scoreEligible'])
        self.assertNotIn('winner',result)

    def test_breaks_and_repeated_clock(self):
        probe = positive()
        for i in range(12):
            self.assertIsNone(probe.push(i,SAMPLE))
        self.assertIsNone(probe.push(13,SAMPLE))
        with self.assertRaises(ValueError):
            probe.push(13,SAMPLE)
        for i in range(14,24):
            self.assertIsNone(probe.push(i,SAMPLE))
        for i in range(24,36):
            self.assertIsNone(probe.push(i,[[3,2], [7,8], [2,18], [8,19]]))

    def test_labels_do_not_steer_events(self):
        model = positive().model
        a = [(i,geometry(SAMPLE),'serve') for i in range(60)]
        b = [(i,x,'0') for i,x,_ in a]
        self.assertEqual(evaluate(a,model)['ticks'],[13])
        self.assertEqual(evaluate(b,model)['ticks'],[13])

    def test_selected_weights(self):
        self.assertEqual(hashes(),json.loads(LOCK.read_text())['sha256'])
        result = json.loads((DIR/'temporal-replay.json').read_text())
        self.assertEqual(hashes(),result['sha256'])
        self.assertTrue(result['developmentReplay'])
        self.assertFalse(result['scoreEligible'])
        self.assertEqual(result['result']['windows'],39)


if __name__ == '__main__':
    unittest.main()
