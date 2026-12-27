import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from . import plai_live as live, plai_live_fit as fit, plai_live_cycle as cycle
from . import plai_silent_notebook as notebook


def observations(count):
    rows = np.zeros((count,37))
    rows[:,0] = np.arange(count)/6
    rows[:,2:12] = 18
    return rows


def fixture():
    # A rise in motion in the last five ticks above a steady active baseline.
    timing = np.zeros(56)
    timing[0] = -13
    timing[34] = 7
    return dict(version=live.VERSION, threshold=.5, timing=timing.tolist(),
                winner=[1.]+[0.]*40)


class Live(unittest.TestCase):
    def test_prefix_invariance_and_no_eof_flush(self):
        rows = observations(240)
        rows[65:70,6:12] = 460
        rows[160:165,6:12] = 460
        def run(items):
            return list(live.replay(items,fixture()))
        events = run(rows)
        self.assertEqual(len(events),2)
        for i in (51,69,70,72,90,158,171):
            self.assertEqual(run(rows[:i]),[p for p in events if p['published'] < i/6-.001])
        rows[120:,6:] = 0
        self.assertEqual(run(rows),events[:1])
        self.assertEqual(events[0]['score']['points'],['15','0'])
        self.assertEqual(events[1]['score']['points'],['30','0'])
        for e in events:
            self.assertAlmostEqual(e['published']-e['endEstimate'],13/6,places=3)
            self.assertEqual(e['published'],round(e['score']['t'],4))
            self.assertFalse(e['score']['scoreCertified'])

    def test_no_cut_or_clock_gap_bridge(self):
        rows = observations(100)
        rows[65:70,6:12] = 460
        rows[70:,1] = 1
        self.assertEqual(list(live.replay(rows,fixture())),[])
        rows[70:,1] = 0
        rows[70:,0] += .5
        self.assertEqual(list(live.replay(rows,fixture())),[])

    def test_silence_and_no_lookahead(self):
        x = observations(90)
        scorer = live.Scorer(fixture())
        for row in x:
            self.assertIsNone(scorer.step(row))
        with self.assertRaises(ValueError):
            scorer.step(x[-1])
        bad = x[-1].copy()
        bad[0] += 1
        bad[7] = np.nan
        with self.assertRaises(ValueError):
            scorer.step(bad)

    def test_inactive_court_gates_peaks(self):
        p = live.Peaks(.1)
        for i in range(120):
            self.assertIsNone(p.push(i/6, .99, .7, active=False))

    def test_model_check(self):
        for bad in [dict(version='x'),dict(threshold=2),dict(timing=[1]),
                    dict(winner=[float('inf')]*41)]:
            with self.assertRaises(ValueError):
                live.Scorer({**fixture(),**bad})

    def test_held_out_and_ambiguous(self):
        x = observations(210)
        arrays = fit.vectors(x)
        rows = [dict(t=10,side='near',confidence='high'),
                dict(t=18,side=None,confidence='low'),
                dict(t=26,side='far',confidence='medium')]
        part = fit.prepare(arrays,rows)
        self.assertEqual(part['sides'].tolist(),[1,-1,0])
        self.assertEqual(set(part['winner'][1]),{0,1})
        self.assertEqual(set(part['winner'][2]),{1,.55})
        with self.assertRaises(ValueError):
            fit.train({'456242219':part})
        with self.assertRaises(ValueError):
            fit.dataset(Path('.'),'456242219')
        for invalid in [[],rows+rows[:1],[dict(rows[0],t=0)],
                        [dict(rows[0],kind='first_fault')],[dict(rows[0],confidence='low')]]:
            with self.assertRaises(ValueError):
                fit.prepare(arrays,invalid)

    def test_private_packaging(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            sample = dict(t=14,side='near',confidence='high',evidence='not_exported')
            for k in (*fit.SOURCES,cycle.TEST):
                (root/(k+'.json')).write_text(json.dumps([sample]))
            with zipfile.ZipFile(io.BytesIO(notebook.bundle(root))) as z:
                self.assertNotIn('annotations/'+cycle.TEST+'.json',z.namelist())
                self.assertIn('swoosh500/plai_live.py',z.namelist())
                self.assertNotIn(b'not_exported',z.read('annotations/'+fit.SOURCES[0]+'.json'))
            script = ''.join(notebook.build(root)['cells'][1]['source'])
            compile(script,'packaged','exec')
            self.assertLess(script.index('plai_live_cycle'),script.index('plai_silent'))
            self.assertNotIn('plai_live_cycle',''.join(notebook.build()['cells'][1]['source']))

    def test_private_cycle_seals_before_reading_evaluation(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            out = root/'results'
            labels = [dict(t=10,side='near',confidence='high'),
                      dict(t=24,side='far',confidence='high')]
            pins = {}
            for k in (*fit.SOURCES,cycle.TEST):
                f = root/('-227334855_'+k+'.mp4')
                f.write_bytes(k.encode())
                pins[k] = (cycle.sha(f),39.9,0)
                if k!=cycle.TEST:
                    (root/(k+'.json')).write_text(json.dumps(labels))
            def stream(path, *, neural):
                self.assertTrue(neural)
                self.assertEqual((out/'weights.json').exists(),cycle.TEST in path.name)
                return iter(observations(240))
            with patch.object(cycle,'observations',side_effect=stream), patch.object(cycle,'PINS',pins):
                result = cycle.run(root,root,out)
            self.assertFalse(result['promoted'])
            self.assertEqual(result['forecastSha256'],cycle.sha(out/'proposals.jsonl'))
            self.assertNotIn(cycle.TEST,result['training'])
            with self.assertRaises(ValueError):
                cycle.checked(f,fit.SOURCES[0])
