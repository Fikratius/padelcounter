"""A preceding incoming ball is a competing live-rally explanation.
Use only earlier virtual stereo positions, never labels or expected score.
The guard downgrades ambiguity, not a certificate of a return."""
import argparse,bisect,json,math
from pathlib import Path
from collections import Counter
import numpy as np

def fragments(points):
    out=[]
    for p in points:
        if not out or p['track']!=out[-1][-1]['track'] or p['t']-out[-1][-1]['t']>.12+1e-8:out.append([])
        out[-1].append(p)
    return out

def approach(arc,s):
    if len(arc)<4 or arc[-1]['t']-arc[0]['t']<.06-1e-8:return None
    t=np.array([p['t']-arc[0]['t'] for p in arc]);x=np.array([p['xyz'] for p in arc])
    X=np.c_[np.ones(len(t)),t];v=np.linalg.lstsq(X,x,rcond=None)[0];rms=float(np.sqrt(np.mean(np.sum((X@v-x)**2,axis=1))))
    if s*(x[-1,1]-x[0,1])<.6 or s*v[1,1]<2 or np.linalg.norm(v[1])>35 or rms>.42:return None
    return dict(start=arc[0]['t'],end=arc[-1]['t'],first=x[0].tolist(),last=x[-1].tolist(),velocity=v[1].tolist(),rms=rms,n=len(arc),track=arc[0]['track'])

def guard(e,ball,ts):
    t=e['t'];s=e['side']
    if not isinstance(e.get('serverXY'),list) or len(e['serverXY'])!=2:return dict(status='missing_server_context',confirmed=False,scoreEligible=False)
    a=ball[bisect.bisect_left(ts,t-1.6):bisect.bisect_right(ts,t)]
    parts=fragments(a);near=[];far=[]
    for p in parts:
        for lane,sign in [(near,s),(far,-s)]:
            arc=[q for q in p if (q['xyz'][1]-10)*sign>0]
            f=approach(arc,s)
            if f:lane.append(f)
    for n in reversed(near):
        if t-n['end']>.35 or math.dist(n['last'][:2],e['serverXY'])>2.5:continue
        for f in reversed(far):
            dt=n['start']-f['end']
            if not .01<=dt<=1.05:continue
            travel=math.dist(f['last'],n['first'])
            if travel/dt>35:continue
            if abs(n['velocity'][1]-f['velocity'][1])>12:continue
            return dict(status='incoming_live_rally_alternative',near=n,far=f,gap=dt,confirmed=False,scoreEligible=False)
    return dict(status='no_supported_incoming_alternative',confirmed=False,scoreEligible=False)

def main():
    p=argparse.ArgumentParser()
    for k in ('rays','serves','out'):p.add_argument(k,type=Path)
    a=p.parse_args();ball=json.loads(a.rays.read_text())['direct'];ts=[p['t'] for p in ball]
    rows=[dict(e,incomingGuard=guard(e,ball,ts)) for e in json.loads(a.serves.read_text())['candidates']]
    for e in rows:print(e['timecode'],e['continuation']['status'],e['incomingGuard']['status'])
    a.out.write_text(json.dumps(dict(candidates=rows,counts=Counter(e['incomingGuard']['status'] for e in rows),scoreEligible=False),indent=2))
if __name__=='__main__':main()
