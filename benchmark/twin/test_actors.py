"""CPU checks for visibility, articulated movement and depth in all four views."""
import unittest
import numpy as np

if __package__:
    from .actors import Actors
    from .optics import Rig
    from .physics import KINDS, R, make_episode
else:
    from actors import Actors
    from optics import Rig
    from physics import KINDS, R, make_episode


class ActorTests(unittest.TestCase):
    def setUp(self):
        self.feet = np.array([[3., 6.], [7., 6.], [3., 14.], [7., 14.]])
        self.vel = np.array([[0., .5], [.1, 0.], [.5, .2], [0., -.4]])
        self.actors = Actors(14)

    def render(self, cam, t=1., feet=None, swings=None, reflection=False):
        img = np.full((cam.h,cam.w),137,np.uint8)
        depth = None if reflection else np.full(img.shape,np.inf,np.float32)
        self.actors.draw(img,cam.project,self.feet if feet is None else feet,
                         self.vel,t,swings or {},cam.side,None,depth)
        return img,depth

    def test_silhouettes_have_depth_in_every_view(self):
        for mount in [1,-1]:
            for cam in Rig(mount=mount).channels():
                img,d = self.render(cam)
                self.assertGreater(np.isfinite(d).sum(),1200)
                self.assertGreater(len(np.unique(img)),30)
                self.assertTrue(np.all(d>0))
                # Chest centre of a same-half player must hide a farther ball.
                player = self.feet[(2 if cam.side==1 else 0)+cam.i%2]
                uv,dist = cam.project(np.array([*player,1.20]))
                x,y = np.rint(uv).astype(int)
                self.assertLess(d[y,x],dist+.12)
                self.assertGreater(d[y,x],dist-.8)
                self.assertTrue(np.isinf(d[0,0]))

    def test_hidden_half_does_not_occlude(self):
        cam = Rig(width=640,height=400).channels()[0]
        img,d = self.render(cam,feet=self.feet[2:])
        self.assertTrue((img==137).all())
        self.assertTrue(np.isinf(d).all())

    def test_pose_animation_replay_and_reflection(self):
        cam = Rig(width=640,height=400).channels()[2]
        first,depth = self.render(cam)
        moved,_ = self.render(cam,1.17)
        hit,_ = self.render(cam,swings={2:(1.,[2.35,13.55,1.23])})
        after,again = self.render(cam)
        self.assertGreater((moved!=first).sum(),100)
        self.assertGreater((hit!=first).sum(),100)
        np.testing.assert_array_equal(first,after)
        np.testing.assert_array_equal(again,depth)
        reflection,_ = self.render(cam,reflection=True)
        self.assertGreater((reflection!=137).sum(),500)
        # Reflection does not cast a second shadow on the ground.
        self.assertLess((reflection!=137).sum(),(first!=137).sum())

    def test_contact_and_paddle_holes(self):
        contact = np.array([3.5,13.5,1.22])
        xyz,commands,_,_ = self.actors._pose(2,self.feet[2],self.vel[2],1.,
                                            (1.,contact),1,None)
        k,j = next(q[:2] for q in commands if q[-2]<0)
        self.assertLess(np.linalg.norm(xyz[k:j].mean(axis=0)-contact),.1)
        img = np.full((60,60),133,np.uint8)
        d = np.full(img.shape,np.inf,np.float32)
        hull = np.array([[10,10],[50,10],[50,50],[10,50]],np.int32)
        self.actors._paddle(img,d,hull,np.array([[30,30]],np.int32),54,2.,185.)
        self.assertEqual(d[17,17],2.)
        self.assertEqual(img[17,17],54)
        self.assertEqual(img[30,30],133)
        self.assertTrue(np.isinf(d[30,30]))

    def test_ball_touches_front_face_at_every_planned_strike(self):
        for kind in KINDS:
            for seed in range(24 if kind == 'smash' else 4):
                fps = 50 if seed%2 == 0 else 100
                scene = make_episode(seed,kind,fps)
                actors = Actors(seed)
                feet = np.asarray(scene['feet'])
                speeds = np.gradient(feet,axis=0)*fps
                for event in scene['events']:
                    player = event['player']
                    if player is None:
                        continue
                    i,t = event['frame'],event['t']
                    ball = np.asarray(event['xyz'])
                    pose,commands,shadows,scale = actors._pose(
                        player,feet[i,player],speeds[i,player],t,
                        (t,ball),event['side'],ball)
                    k,j = next(q[:2] for q in commands if q[-2]<0)
                    face = pose[k:j]
                    offset = ball-face.mean(axis=0)
                    with self.subTest(kind=kind,seed=seed,player=player):
                        self.assertAlmostEqual(np.linalg.norm(offset),R+.019*scale)
                        np.testing.assert_allclose((face-face[0])@offset,0.,atol=1e-8)
                        self.assertLess(offset[1]*event['side'],0.)
                        if kind == 'smash' and seed == 8 and ball[2] > 2:
                            # Regression: this high ball was 35 cm beyond centre.
                            self.assertGreater(pose[commands[0][0],2],.30)
                            for a,b in shadows:
                                self.assertLess(pose[a:b,2].max(),.002)


if __name__ == '__main__':
    unittest.main()
