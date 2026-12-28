"""Synthetic examples of late contact evidence, without game times or real pixels."""
import unittest

import numpy as np

from . import plai_contacts as contacts
from . import plai_from_video as video
from . import plai_flash_rig as rig


def sample(t=5.):
    return dict(t=t,availableAt=t+2.3,scoreEligible=False,margin=-.4,side='far',cue=0.,
                evidence='motion')


def shot():
    return [dict(frame=i,x=400+(i-100)*5,y=110,readyFrame=i+12,scoreEligible=False,
                 provenance='source_candidate') for i in range(100,136)]


class ContactTests(unittest.TestCase):
    def test_stalls_and_passes(self):
        a = np.arange(-15,21)/30
        block = np.column_stack([a+5, np.full_like(a,450.),np.minimum(145,130+112*a)])
        self.assertEqual(contacts.mesh(5.,block),1)
        self.assertEqual(contacts.review(sample(),block,[])['side'],'near')
        block[:,2] = 130+112*a
        self.assertFalse(contacts.mesh(5.,block))

    def test_edge_prior_contact_veto(self):
        times = np.arange(-30,20)/30
        path = np.column_stack([5+times, np.full_like(times,190.), 210+220*times])
        self.assertEqual(contacts.flank(5.,path,[])[1],1)
        self.assertIsNone(contacts.flank(5.,path,[dict(t=4.5,y=227)]))

    def test_second_contact_veto(self):
        p = dict(t=3.,x=500.,y=200.,bounceSide='near',postVelocity=[1.,-4.],impulse=10)
        q = dict(t=3.5,x=515.,y=200.,bounceSide='near',preVelocity=[1.,4.],impulse=7)
        a = np.arange(16)
        path = np.column_stack([3+a/30,500+a,200-4*a*(1-a/15)])
        self.assertEqual(contacts.second(5.,path,[p,q]),(3.5,-1))
        self.assertIsNone(contacts.second(5.,path,[p,dict(q,bounceSide='far')]))
        self.assertIsNone(contacts.second(5.,path,[p,dict(q,impulse=17)]))

    def test_prefix_and_no_reference_inputs(self):
        dots=shot()
        first, = video.from_pixels(dots,[],205)
        self.assertFalse(first['scoreEligible'])
        self.assertEqual(list(video.from_pixels(dots,[],200)),[])
        more=dots+[dict(r,frame=r['frame']+90,readyFrame=r['readyFrame']+90) for r in dots]
        self.assertEqual(first,list(video.from_pixels(more,[],410))[0])
        self.assertEqual(list(contacts.revise([first],dots,[])),
                         list(contacts.revise([first],more,[])))
        late = dict(provenance='source_floor_candidate',scoreEligible=False,
                    t=first['t'],availableAt=first['availableAt']+1)
        self.assertEqual(list(contacts.revise([first],dots,[])),
                         list(contacts.revise([first],dots,[late])))
        with self.assertRaises(ValueError):
            list(contacts.revise([dict(first,scoreEligible=True)],dots,[]))
        with self.assertRaises(ValueError):
            list(contacts.revise([first,first],dots,[]))

    def test_estimate_only(self):
        item, = video.ledger([sample()])
        self.assertFalse(item['provisional']['scoreCertified'])
        self.assertEqual(item['provisional']['points'],['0','15'])
        with self.assertRaises(ValueError):
            list(video.ledger([dict(sample(),scoreEligible=True)]))

    def test_rig_copies_observed_feet_only(self):
        s = dict(source='PLAI',synthetic=True,physicalCapture=False,scoreEligible=False,
                 start=0,end=2)
        h = dict(clockId='twin-pixels',mountSide=1,schema='swoosh-rays-v1',fps=50,start=0)
        p = dict(t=0,players=dict(players=[dict(observed=True,xy=[2,5]),
                                          dict(observed=False,xy=[2,10])]))
        _,people = rig.prepare(s,iter([h,p]),0,1)
        self.assertEqual(people,[[0,[[2,15]]]])
        with self.assertRaises(ValueError):
            rig.prepare(dict(s,scoreEligible=True),iter([h,p]),0,1)
