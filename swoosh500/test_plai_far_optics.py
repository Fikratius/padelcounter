import math
import unittest

import numpy as np

from benchmark.twin.optics import Rig
from .plai_far_optics import Spot, arc, lights, locate, packet, paired, refine


class FarOpticsTest(unittest.TestCase):
    def setUp(self):
        self.lenses = Rig(width=640,height=400).channels(19, True)
        self.cams = [c.spec() for c in self.lenses]
        self.streams = {c.id:{} for c in self.lenses}
        self.spots = {}
        for camera in self.lenses[2:]:
            for i in range(7):
                xy,_ = camera.project([4.+i*.18, 18., 1.4+i*.12])
                point = Spot(tuple(map(float,xy)),103.,4)
                self.streams[camera.id][i] = ((i+2)/30+.04,[point])
                if camera.i==2:
                    self.spots[i] = point
        self.row = dict(t=.1, readyAt=.3,candidates=[])
        self.prior = [[packet(c.spec(),self.streams[c.id][i][1][0].xy,i,.2+i/30)
                       for c in self.lenses[2:]] for i in range(3)]

    def test_pulse_requires_compact_foreground(self):
        bg = np.full((54,72),47,np.uint8)
        frame = bg.copy()
        frame[15:17,20:23] = 133
        frame[24:45,30:51] = 223
        [spot] = lights(bg,frame,bg)
        np.testing.assert_allclose(spot.xy,[21,15.5])
        self.assertEqual(lights(bg,frame,frame),[])

    def test_depth_disparity_and_parallax(self):
        xyz = np.array([4.,18.,1.7])
        rays=[]
        for camera in self.lenses[2:]:
            xy,_ = camera.project(xyz)
            ray = packet(camera.spec(),xy,3,.3)
            rays.append(ray)
            vec = xyz-camera.o
            np.testing.assert_allclose(ray['direction'],vec[[1,0,2]]/np.linalg.norm(vec),atol=1e-7)
        self.assertTrue(paired(*rays))
        self.assertFalse(paired(rays[0],rays[0]))
        self.assertFalse(paired(rays[0],dict(rays[1],direction=rays[0]['direction'])))

    def test_no_interpolated_or_late_rays(self):
        self.assertEqual(len(locate(self.row,3,0,self.cams,self.streams,self.prior)),2)
        for c in self.lenses[2:]:
            self.streams[c.id][3] = (math.nextafter(.3,1.),self.streams[c.id][3][1])
        self.assertFalse(locate(self.row,3,0,self.cams,self.streams,self.prior))
        for c in self.lenses[2:]:
            del self.streams[c.id][3]
        self.assertFalse(locate(self.row,3,0,self.cams,self.streams,self.prior))

    def test_late_support_and_static_spare(self):
        sequence = dict(list(self.streams['1:0'].items())[3:6])
        self.assertGreater(arc(self.spots[3],sequence,3,.3),0)
        self.assertEqual(arc(self.spots[3],sequence,3,.268),0)
        fixed = {i:(.2,[self.spots[3]]) for i in range(7)}
        self.assertEqual(arc(self.spots[3],fixed,3,.3),0)

    def test_existing_rays_and_clock_unchanged(self):
        first = packet(self.cams[2],self.spots[3].xy,3,.3)
        row = dict(self.row,candidates=[first])
        [second] = locate(row,3,0,self.cams,self.streams,self.prior)
        self.assertEqual(second['camera'],'1:1')
        self.assertEqual(second['readyAt'],row['readyAt'])
        self.assertEqual(row['candidates'],[first])
        self.assertFalse(locate(dict(row,candidates=[first,second]),3,0,self.cams,self.streams,self.prior))

    def test_reject_teacher_data(self):
        with self.assertRaises(ValueError):
            list(refine(iter([dict(positions=[])]),{},{}))

    def test_matching_timebase_and_no_end_flush(self):
        head = dict(schema='swoosh-rays-v1', matchId='trial',clockId='twin-pixels',fps=30,
                    mountSide=1,firstServerSide=1,nearTeam=0,start=8.,format='golden',setsToWin=2)
        meta = dict(cameras=self.cams,count=10)
        rows = [dict(t=8.+i/30, readyAt=8.+(i+6)/30, candidates=[]) for i in range(10)]
        stream = list(refine(iter([head]+rows),meta,self.streams))
        self.assertEqual(stream[0],head)
        self.assertEqual(len(stream),6)
        self.assertTrue(all(row['readyAt']<=8.+10/30 for row in stream[1:]))
        for bad in (dict(rows[0], t=8.01),dict(rows[0],readyAt=8.3),dict(rows[0],xyz=[])):
            with self.assertRaises(ValueError):
                list(refine(iter([head,bad]),meta,self.streams))
