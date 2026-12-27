import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from . import render


class Replay(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.points = [dict(t=.6, side='near', team=0), dict(t=1.2, side=None, team=None),
                       dict(t=1.6, side='far', team=None)]
        self.rules = dict(format='golden', setsToWin=2)
        self.card = render.build(self.points, self.rules, change_ends=False)

    def test_abstention_keeps_counts_not_a_guessed_score(self):
        frames = list(render.states(self.points, self.card))
        self.assertEqual([s[1] for s in frames], [(0,0,0), (1,0,0), (1,0,1), (1,1,1)])
        self.assertEqual(frames[1][2]['points'], ['15','0'])
        self.assertIsNone(frames[2][2]['points'])
        self.card['timeline'].clear()
        self.assertEqual(list(render.states(self.points,self.card))[-1], (1.6, (1,1,1), {}))

    def test_seals_masks_and_recomputed_consensus(self):
        doc = dict(schema='plai-blind-prediction-v1', method='plai-rally-v1', complete=False,
                   videoSha256=render.SOURCE, duration=2781.503033, overlayMasked=True,
                   mask=[0,0,.35,.28], wallMask=[.65,0,.35,.15], audioUsed=False,
                   manual=False, referenceProvided=False, scoreCertified=False,
                   scoreEligible=False, changeEnds=False, cuts=[], scorecard=self.card,
                   rules=self.rules, points=self.points)
        forecast, video = self.work/'forecast.json', self.work/'video.mp4'
        video.write_bytes(b'wrong video')
        forecast.write_text(json.dumps(doc))
        seal = render.digest(forecast)
        with self.assertRaisesRegex(ValueError, 'recording'):
            render.verify(video,forecast,seal)
        with patch.object(render,'SOURCE',render.digest(video)):
            doc['videoSha256'] = render.SOURCE
            forecast.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, 'forecast'):
                render.verify(video,forecast,seal)
            self.assertEqual(render.verify(video,forecast,render.digest(forecast))[1],self.card)
            doc['method'] = 'plai-transfer-v1'
            forecast.write_text(json.dumps(doc))
            self.assertEqual(render.verify(video,forecast,render.digest(forecast))[1],self.card)
            for overrides in (dict(method='unrecognized'), dict(wallMask=[]), dict(audioUsed=True),
                              dict(scorecard={})):
                forecast.write_text(json.dumps(dict(doc, **overrides)))
                with self.assertRaises(ValueError):
                    render.verify(video,forecast,render.digest(forecast))

    def test_both_native_masks_precede_resize(self):
        cmd = render.command(self.work/'sample.mp4')
        filters = cmd[cmd.index('-vf')+1]
        for mask in ('x=0:y=0:w=672:h=304','x=1248:y=0:w=672:h=162'):
            self.assertLess(filters.index(mask),filters.index('scale='))
        self.assertEqual(cmd[cmd.index('-map'):cmd.index('-filter_threads')],
                         '-map 0:v:0 -an -sn -dn -map_metadata -1 -map_chapters -1'.split())

    def test_cannot_overwrite_or_write_inside_a_repository(self):
        out = self.work/'replay.mp4'
        out.write_bytes(b'original')
        with self.assertRaises(ValueError):
            render.render(self.work/'clip.mp4',self.work/'results.json','',out)
        self.assertEqual(out.read_bytes(),b'original')
        (self.work/'.git').mkdir()
        with self.assertRaisesRegex(ValueError,'private'):
            render.render(self.work/'clip.mp4',self.work/'results.json','',self.work/'another.mp4')

    @unittest.skipUnless(importlib.util.find_spec('PIL') and shutil.which('ffmpeg')
                         and shutil.which('ffprobe'), 'optional replay dependencies')
    def test_silent_clip_uses_each_board_and_preserves_the_tail(self):
        from PIL import Image, ImageChops, ImageStat
        if b'libx264 ' not in subprocess.check_output(['ffmpeg','-v','error','-encoders']):
            self.skipTest('libx264 unavailable')
        try:
            render.panels(self.work,dict(points=self.points),self.card)
        except OSError as error:
            if 'cannot open resource' in str(error):
                self.skipTest('DejaVu Sans unavailable')
            raise
        video = self.work/'clip.mp4'
        subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=gray:s=1920x1080:r=30:d=2',
                        '-c:v','libx264','-threads','2','-preset','ultrafast',str(video)],check=True)
        subprocess.run(render.command(video),cwd=self.work,check=True)
        out = self.work/'replay.mp4'
        self.assertEqual(render.check_output(out,2)['nb_frames'],'30')
        raw = subprocess.check_output(['ffmpeg','-v','error','-i',str(out),'-vf','crop=336:82:624:0',
                                       '-f','rawvideo','-pix_fmt','gray','-'])
        targets = []
        for path in sorted(self.work.glob('p*.png')):
            with Image.open(path) as im:
                targets.append(im.crop((624,0,960,82)).convert('L'))
        for index, expected in ((0,0),(8,0),(10,1),(19,2),(29,3)):
            frame = Image.frombytes('L',(336,82),raw[index*336*82:(index+1)*336*82])
            error = [ImageStat.Stat(ImageChops.difference(frame,t)).mean[0] for t in targets]
            self.assertEqual(error.index(min(error)),expected)
