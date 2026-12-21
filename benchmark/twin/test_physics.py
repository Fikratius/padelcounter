"""Physics regression and optional reproducible coverage audit.

Run with --audit PATH to validate 10,000 independent scenes. Rendered video
and model training counts are intentionally not inferred from that total.
"""
import json
import unittest
from pathlib import Path
import numpy as np

if __package__:
    from .physics import KINDS, R, make_episode
else:
    from physics import KINDS, R, make_episode


def check_scene(a):
    x=np.asarray(a['xyz'])
    f=np.asarray(a['feet'])
    fps=a['fps']
    assert np.isfinite(x).all() and np.isfinite(f).all()
    assert x.shape==(len(f),3) and f.shape==(len(x),4,2)
    assert 2.5<=(len(x)-1)/fps<=6.
    assert (x >= R-1e-6).all() and (x[:,:2]<=[10-R+1e-6,20-R+1e-6]).all()
    assert (f>=0).all() and (f[:, :, 0]<=10).all() and (f[:, :, 1]<=20).all()
    assert (f[:,:2,1]<10).all() and (f[:,2:,1]>10).all()
    speed=float(np.linalg.norm(np.diff(x,axis=0), axis=-1).max()*fps)
    footspeed=float(np.linalg.norm(np.diff(f,axis=0), axis=-1).max()*fps)
    assert speed<45 and footspeed<6
    es=a['events']
    assert all(0<=e['frame']<len(x) for e in es)
    assert all(l['t']<r['t'] for l,r in zip(es,es[1:]))
    assert [e['kind'] for e in es[:2]]==['serve_bounce','serve']
    assert abs(es[1]['xyz'][1]-10)>6.95 and es[1]['xyz'][2]<1.1
    terminal=es[a['terminal']]
    hits=[e for e in es if e['kind'] in ('serve','hit')]
    for e in hits:
        foot=f[e['frame'],e['player']]
        assert (foot[1]-10)*e['side']>0
        assert np.linalg.norm(foot-e['xyz'][:2])<1.10
    for e in es:
        u,v,w=e['xyz']
        if e['kind']=='crossing':
            assert abs(v-10)<1e-6 and w>.88+R
        elif e['kind'] in ('floor','serve_bounce'):
            assert abs(w-R)<1e-6
        elif e['kind']=='back_glass':
            assert abs(min(v,20-v)-R)<1e-6
        elif e['kind']=='side_glass':
            assert abs(min(u,10-u)-R)<1e-6
        elif e['kind']=='net':
            assert abs(abs(v-10)-R)<1e-6 and w<.88
    if a['kind'] in ('let','serve_fault'):
        assert a['winner'] is None and len(hits)==1
    else:
        assert len(hits)>=2
        bounce=next(e for e in es if e['kind']=='floor')
        assert bounce['t']<hits[1]['t']
        assert bounce['side']==-hits[0]['side']
        assert abs(bounce['xyz'][1]-10)<6.95
        assert (bounce['xyz'][0]-5)*(hits[0]['xyz'][0]-5)<0
        if a['kind']=='net':
            assert any(e['kind']=='net' for e in es)
            assert terminal['kind']=='floor' and terminal['side']==hits[-1]['side']
            assert a['winner']==-hits[-1]['side']
        elif a['kind'] in ('glass','side_wall'):
            assert terminal['kind']==('back_glass' if a['kind']=='glass' else 'side_glass')
            assert terminal['side']==a['winner']==-hits[-1]['side']
            assert not any(e['kind']=='floor' and hits[-1]['t']<e['t']<terminal['t'] for e in es)
        else:
            assert terminal['kind']=='floor'
            assert terminal['side']==-a['winner']==-hits[-1]['side']
            assert sum(e['kind']=='floor' and hits[-1]['t']<e['t']<=terminal['t'] for e in es)==2
    assert a['synthetic'] and not a['scoreEligible']
    return speed, footspeed


class TestPhysics(unittest.TestCase):
    def test_scenarios(self):
        for kind in KINDS:
            for seed in range(8):
                a=make_episode(seed,kind,50)
                check_scene(a)
                b=make_episode(seed,kind,100)
                check_scene(b)
                self.assertEqual(a['winner'],b['winner'])
                np.testing.assert_allclose(a['xyz'], b['xyz'][::2], atol=1e-8)
                self.assertEqual(a,json.loads(json.dumps(a)))

    def test_validation(self):
        with self.assertRaises(ValueError):
            make_episode(42,'arc',50)
        with self.assertRaises(ValueError):
            make_episode(42,KINDS[0],30)

    def test_determinism(self):
        self.assertEqual(make_episode(5,'glass',50),make_episode(5,'glass',50))


def audit(count=10000):
    from collections import Counter
    stats=dict(episodes=count,source='synthetic physics only',scenarios=Counter(),
               chosenFPS=Counter(),winners=Counter(),events=Counter(),ticks=0,
               maxBallSpeed=0.,maxFootSpeed=0.,maxHeight=0.,physicallyCaptured=False)
    for seed in range(count):
        kind=KINDS[seed%len(KINDS)]
        fps=(50,100)[(seed//len(KINDS))%2]
        a=make_episode(seed,kind,fps)
        try:
            speed,foot=check_scene(a)
        except AssertionError:
            print("failed",seed,kind,fps,a['events'],flush=True)
            raise
        stats['scenarios'][kind]+=1
        stats['chosenFPS'][fps]+=1
        stats['events'].update(e['kind'] for e in a['events'])
        stats['winners'][str(a['winner']) if a['winner'] is not None else 'unresolved']+=1
        stats['ticks']+=len(a['xyz'])
        stats['maxBallSpeed']=max(stats['maxBallSpeed'],speed)
        stats['maxFootSpeed']=max(stats['maxFootSpeed'],foot)
        stats['maxHeight']=max(stats['maxHeight'],max(p[2] for p in a['xyz']))
        if (seed+1)%1000==0:
            print(seed+1,flush=True)
    return stats


if __name__=='__main__':
    import sys
    if len(sys.argv)==3 and sys.argv[1]=='--audit':
        path=Path(sys.argv[2])
        result=audit()
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(result,indent=2)+'\n')
        print(result)
    else:
        unittest.main()
