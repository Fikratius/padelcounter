"""Causal persistent-image-location annotation; not a ball/no-ball classifier.

A stationary candidate may be a held or stopped ball. Keep it as a reserve
instead of deleting it. The detector history uses only earlier frames in
the same camera and segment; never labels or other-camera observations.
"""
import math
from collections import deque

def annotate(frames,*,lookback=.25,radius=2.,min_frames=8,min_span=.12,min_fraction=.65):
    history=deque();out=[];last=None
    for f in frames:
        t=f['t']
        if last is not None and t<=last:raise ValueError('nonmonotonic image history')
        last=t
        while history and t-history[0]['t']>lookback:history.popleft()
        detections=[]
        for n in f['detections']:
            support=[p['t'] for p in history if any(math.hypot(n['x']-q['x'],n['y']-q['y'])<=radius for q in p['detections'])]
            stationary=len(support)>=min_frames and support[-1]-support[0]>=min_span and len(support)>=min_fraction*len(history)
            detections.append({**n,'persistentStationary':bool(stationary),'stationarySupportFrames':len(support)})
        out.append({**f,'detections':detections})
        history.append(f)
    return out

def ordered(detections):return sorted(detections,key=lambda n:(bool(n.get('persistentStationary',False)),-n['confidence']))
