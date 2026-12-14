"""Measured player tracklets with bounded occlusion recovery; not team identity."""
import numpy as np
from scipy.optimize import linear_sum_assignment

class PlayerTracklets:
    def __init__(self,max_gap=1.5,max_speed=10.,margin=.12):
        self.max_gap=max_gap; self.max_speed=max_speed; self.margin=margin
        self.active={}; self.next_id=0; self.last=None; self.recovered=0; self.ambiguous=0; self.expired=0; self.samples=0; self.links=0
    def step(self,t,players):
        if not np.isfinite(t) or self.last is not None and t<=self.last:raise ValueError('nonmonotonic player clock')
        self.last=t; self.samples+=1
        for k in list(self.active):
            if t-self.active[k]['t']>self.max_gap:del self.active[k]; self.expired+=1
        ids=list(self.active); xy=[np.asarray(p['xy'],float) for p in players]; app=[np.asarray(p['appearance'],float) for p in players]
        cost=np.full((len(ids),len(players)),1e6)
        for i,k in enumerate(ids):
            a=self.active[k]; dt=t-a['t']; pred=a['xy']+a['v']*min(dt,.5)
            for j,b in enumerate(xy):
                delta=np.linalg.norm(b-a['xy']); d=min(np.linalg.norm(e-app[j]) for e in a['bank']); motion=np.linalg.norm(b-pred)
                if delta<=self.max_speed*dt+.45 and d<=.65 and motion<=2.+2*dt:cost[i,j]=motion/(.6+dt)+.9*d
        assigned={}; used=set(); blocked=set()
        if cost.size:
            # Include explicit abstention columns so a bad pairing is never forced.
            aug=np.concatenate([cost,np.full((len(ids),len(ids)),2.0)],axis=1)
            ii,jj=linear_sum_assignment(aug)
            for i,j in zip(ii,jj):
                if j>=len(players) or cost[i,j]>=2.:continue
                alternatives=[cost[i,k] for k in range(len(players)) if k!=j]+[cost[k,j] for k in range(len(ids)) if k!=i]+[2.]
                if min(alternatives)-cost[i,j]<self.margin:
                    self.ambiguous+=1; blocked.add(j);continue
                k=ids[i];a=self.active[k];dt=t-a['t']; gap=a['missed']>0
                self.recovered+=int(gap);self.links+=1
                v=(xy[j]-a['xy'])/dt; a['v']=.5*a['v']+.5*v
                if not gap and cost[i,j]<.55 and np.linalg.norm(app[j]-a['bank'][0])<.45:
                    a['bank'].append(app[j]);a['bank']=a['bank'][:1]+a['bank'][1:][-7:]
                a.update(xy=xy[j],t=t,missed=0);assigned[j]=k;used.add(k)
        for k in ids:
            if k not in used:self.active[k]['missed']+=1
        out=[]
        for j,p in enumerate(players):
            if j in assigned:k=assigned[j];status='linked'
            elif j in blocked or any(cost[:,j]<2.):k=None;status='ambiguous'
            else:
                self.next_id+=1;k=self.next_id;status='new';self.active[k]=dict(xy=xy[j],v=np.zeros(2),t=t,bank=[app[j]],missed=0)
            out.append(dict(p,trackletId=k,trackletStatus=status,observed=True,identityCertified=False))
        return out
    def report(self):return dict(samples=self.samples,created=self.next_id,links=self.links,recovered=self.recovered,ambiguous=self.ambiguous,expired=self.expired,identityCertified=False)
