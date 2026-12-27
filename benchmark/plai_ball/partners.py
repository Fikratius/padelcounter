"""Experimental offline winner votes from camera-normalized pair movement.

No row, player identity, match totals, rally labels, court colour or time index
is a feature. All proposals use the same frozen timing pass. We test whether a
pair held the net, came together after play, or had a strong WPT motion vote.
These are cues, never observations of a fault. They may also describe losing.
"""
import numpy as np
from scipy.stats import rankdata

from benchmark.plai_blind.replay import projection, project
from benchmark.plai_blind.verify import score_progress
from .scorecard import build


def _shape(mini):
    """Width and forward position of foreground in two court-relative views."""
    if mini.dtype!=np.uint8 or mini.shape[1:]!=(90,160,3) or len(mini)<90:
        raise ValueError('expected masked YUV court frames at 6 Hz')
    sy,sx=projection()
    y,x=np.indices((90,160))
    inside=(abs(x-80)<22+.425*y)&((sx>=57)|(sy>=27))&((sx<=102)|(sy>=15))
    bg=np.median(mini[::30],axis=0).astype(np.int16)
    out=np.full((len(mini),2,2),np.nan)
    # Bound memory independently of the recording length.
    for side,region in enumerate(((y>=44)&(y<84),(y>=23)&(y<41))):
        mask=inside&region
        u=(x[mask]-80)/(23+.43*y[mask])
        depth=-np.abs(y[mask]-43)
        for i in range(0,len(mini),240):
            d=np.abs(mini[i:i+240,mask].astype(np.int16)-bg[mask])
            fg=(d[...,0]>21)|(d[...,1]>18)|(d[...,2]>21)
            size=fg.sum(1)
            good=size>=(12 if side==0 else 5)
            weights=fg[good]/size[good,None]
            cx=weights@u
            ix=i+np.flatnonzero(good)
            out[ix,side,0]=np.sqrt(np.maximum(0,weights@(u*u)-cx*cx))
            out[ix,side,1]=weights@depth
    return out


def _features(positions,stops):
    """Approach over 0.5–4 s and net pressure in the preceding 2 s."""
    out=np.full((len(stops),2,2),np.nan)
    for i,t in enumerate(stops):
        k=round(t*6)
        if k<12 or k+24>len(positions):
            continue
        for side in (0,1):
            before=positions[k-12:k,side]
            after=positions[k+3:k+24,side,0]
            before=before[np.isfinite(before).all(axis=1)]
            after=after[np.isfinite(after)]
            if len(before)>=7 and len(after)>=12:
                out[i,side]=[np.median(before[:,0])-np.quantile(after,.2),
                             np.median(before[:,1])]
    return out


def _rank(a):
    """Centre each camera end separately to avoid scale and kit bias."""
    a=np.asarray(a,float)
    good=np.isfinite(a)
    out=np.full(len(a),np.nan)
    if good.sum()>=8 and np.ptp(a[good])>1.e-7:
        out[good]=(rankdata(a[good])-.5)/good.sum()-.5
    return out


def decisions(features,motion):
    near,far=features[:,0,:],features[:,1,:]
    margins=np.column_stack([_rank(near[:,k])-_rank(far[:,k]) for k in (0,1)]
                            +[_rank(motion)])
    votes=[]
    for values in margins:
        good=np.isfinite(values)
        margin=round(float(np.mean(values[good])),6) if good.sum()>=2 else None
        side=None if not margin else ('near' if margin>0 else 'far')
        votes.append(dict(side=side,reason=None if side else 'insufficient_context',
                          margin=margin,weak=margin is None or abs(margin)<.10,
                          cues=[round(float(v),6) if np.isfinite(v) else None for v in values]))
    return votes


def forecast(mini,source):
    """Produce an explicitly separate scenario, keeping the conservative run intact."""
    if (source['method']!='plai-transfer-v1' or source['cuts'] or source['changeEnds']
            or source.get('manual',False) or source['audioUsed'] or not source['overlayMasked'] or source['referenceProvided']
            or source['wallMask']!=[.65,0,.35,.15] or source['mask']!=[0,0,.35,.28]
            or abs(len(mini)-source['duration']*6)>2):
        raise ValueError('expected continuous fixed-end masked transfer run')
    times=[p['t'] for p in source['points']]
    motion=[p['nearVote'] for p in source['points']]
    values=decisions(_features(_shape(mini),times),motion)
    rows=[dict(v,t=t) for v,t in zip(values,times,strict=True)]
    rules=source['rules']
    points=project(rows,rules,[],change_ends=False)
    card=build(points,rules,change_ends=False)
    progress=score_progress(points,rules)
    return dict(source,method='plai-partners-v1',points=points,scorecard=card,
                projectedFromZero=progress,blockedBy=progress['blockedBy'],
                scenarioOnly=True,weakDecisions=sum(p['weak'] for p in rows),
                complete=False,scoreEligible=False,scoreCertified=False)


def position(source):
    """Exploratory single-cue alternative. Keep only bilateral observations.

    Selection of this feature was informed by the preliminary development
    review. Never use its results as evidence on an unseen match. Occlusion
    can remove a true point. Weak margins are not calibrated probabilities.
    """
    if source['method']!='plai-partners-v1' or not source['scenarioOnly'] or source['changeEnds']:
        raise ValueError('expected fixed-end partner hypotheses')
    rows=[]
    for point in source['points']:
        depth=point['cues'][1]
        if depth is None:
            continue
        side=None if depth==0 else ('near' if depth>0 else 'far')
        rows.append(dict(t=point['t'],side=side,margin=depth,weak=abs(depth)<.10,
                         reason='weak_vote' if side is None else None))
    rules=source['rules']
    points=project(rows,rules,[],change_ends=False)
    card=build(points,rules,change_ends=False)
    progress=score_progress(points,rules)
    return dict(source,method='plai-position-v1',points=points,scorecard=card,
                projectedFromZero=progress,blockedBy=progress['blockedBy'],
                excludedForVisibility=len(source['points'])-len(rows),
                developmentSelection=True,weakDecisions=sum(r['weak'] for r in rows))
