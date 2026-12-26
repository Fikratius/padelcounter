"""Offline PLAI input contract. No video, model weights or provider access needed."""
import io
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import zipfile

import numpy as np

from benchmark.source_vision import plai_visual as visual, run_plai_pipeline as pipeline
from . import plai_cycle as cycle, plai_twin_pipeline as pilot


def load(name, av, cv2):
    with patch.dict(sys.modules, av=av, cv2=cv2):
        return runpy.run_module('benchmark.source_vision.' + name)


class Visual(unittest.TestCase):
    def test_kaggle_bundle_and_contract(self):
        with zipfile.ZipFile(io.BytesIO(cycle.package())) as z:
            self.assertEqual(z.read('benchmark/source_vision/plai_visual.py'), Path(visual.__file__).read_bytes())
        for change in (dict(audio=[]), dict(audioPrefixes=[]), dict(overlayMasked=False),
                       dict(audioUsed=True), dict(mask=[0, 0, .301, .235])):
            with self.assertRaises(ValueError):
                visual.require_visual(dict(visual.metadata(), **change))
        visual.require_court_mask(dict(mask=[0, 0, .301, .235]))

    def test_pilot_and_training_reject_unverified_reconstruction(self):
        def invalid(cmd, **kwargs):
            output = Path(cmd[4])
            output.mkdir()
            (output/'report.json').write_text('{"audioUsed": true}')
        with tempfile.TemporaryDirectory() as root, patch.object(subprocess,'run',side_effect=invalid) as run:
            request = dict(start=60, end=120)
            with self.assertRaisesRegex(ValueError,'video-only'):
                cycle.extract('video', 'pose', Path(root), request, time.time()+60)
            cli = ['pilot','video','pose','geometry','weights','calibration',str(Path(root)/'pilot'),
                   '--end','60','--near-team','0','--mount','1']
            with patch.object(sys,'argv',cli), patch.object(pilot,'run') as twin:
                with self.assertRaisesRegex(ValueError,'video-only'):
                    pilot.main()
                twin.assert_not_called()
            self.assertEqual(run.call_count,2)

    def test_video_stream_only_masked_before_resize(self):
        av, cv = MagicMock(), MagicMock()
        stream = SimpleNamespace(codec_context=SimpleNamespace(width=960, height=540), time_base=.04)
        clip = av.open.return_value.__enter__.return_value
        clip.streams.video = [stream]
        class Plane(bytearray):
            pass
        planes = []
        for w,h in ((960,540), (480,270), (480,270)):
            plane = Plane(b'\xff'*(w*h))
            plane.height, plane.width, plane.line_size = h,w,w
            planes.append(plane)
        clip.decode.return_value = [SimpleNamespace(time=i/25, format=SimpleNamespace(name='yuv420p'),
            planes=planes, to_ndarray=lambda **kw: np.full((540,960,3),255,np.uint8)) for i in range(8)]
        cv.resize.side_effect = lambda arr, *a, **kw: arr
        court = load('court_video', av, cv)
        args = court['extract'].__globals__
        with patch.dict(args, transients=MagicMock(side_effect=AssertionError('audio decoded')),
                        court_frame=lambda batch, mask: [batch[2][0]], rear_frame=lambda batch: []):
            visual.require_visual(court['extract']('fixture',0,.32,plai=True))
            with self.assertRaises(ValueError):
                court['extract']('fixture',0,.32,plai=True,progressive=True)
        clip.decode.assert_called_once_with(stream)
        for call, value in zip(cv.resize.call_args_list[:4], (16,16,128,128), strict=True):
            image = call.args[0]
            h,w = image.shape
            self.assertEqual(image[int(h*.28),int(w*.35)-1], value)
            self.assertEqual(image[0,int(w*.35)], 255)
        clip.decode.reset_mock()
        people = load('rig_pari_people',av,cv)
        samples = list(people['frames']('fixture',0,1,.32,plai=True))
        clip.decode.assert_called_once_with(stream)
        for _,image in samples:
            self.assertFalse(image[:152,:336].any())
            self.assertTrue(image[152,:336].all())

    @unittest.skipUnless(shutil.which('node'), 'needs Node')
    def test_scene_accepts_only_silent_plai(self):
        script = """
        const {reconstruct}=require('./benchmark/source_vision/rig_pari_scene');
        const assert=require('node:assert/strict');
        const data={schema:'court-pixels-v1',featureWidth:960,rows:[],rear:[],...JSON.parse(process.argv[1])};
        assert.deepEqual(reconstruct(data),[]);
        assert.throws(()=>reconstruct({...data,audio:[]}));
        assert.throws(()=>reconstruct({...data,audioUsed:true}));
        assert.deepEqual(reconstruct({...data,mask:[0,0,.301,.235]}),[]);
        """
        subprocess.run(['node','-e',script,json.dumps(visual.metadata())],cwd=cycle.ROOT,check=True)

    def test_plai_default_and_cache_rejection(self):
        with tempfile.TemporaryDirectory() as root:
            pose = Path(root)/'pose.json'
            pose.write_text(json.dumps(dict(C=[1,1,1],R=[],f=1,c=[0,0])))
            out = Path(root)/'out'
            def process(cmd, **kwargs):
                if cmd[1].endswith('court_video.py'):
                    self.assertIn('--visual-only',cmd)
                    self.assertEqual(float(cmd[4]),60.25)
                    self.assertIn('--plai',cmd)
                    Path(cmd[5]).write_text(json.dumps(visual.metadata()))
                elif cmd[1].endswith('rig_pari_people.py'):
                    self.assertIn('--plai',cmd)
                    Path(cmd[6]).write_text('[]')
                else:
                    Path(cmd[3]).write_text('{"positions":[]}')
                return SimpleNamespace(returncode=0)
            cli = ['runner','test.mp4',str(pose),str(out),'--near-team','0','--end','60.25','--reconstruct-only']
            with patch.object(sys,'argv',cli), patch.object(subprocess,'run',side_effect=process) as run:
                pipeline.main()
                visual.require_visual(json.loads((out/'report.json').read_bytes()))
                self.assertEqual(run.call_count,3)
                with self.assertRaises(SystemExit), patch.object(sys,'stderr',io.StringIO()):
                    pipeline.main()
                self.assertEqual(run.call_count,3)
