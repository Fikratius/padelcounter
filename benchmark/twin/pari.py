"""Replay a sparse offline scene from the PARI broadcast. No scoreboard or rally times."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from .render import render_episode

FIXTURE = Path(__file__).resolve().parents[1]/'source_vision/results/rig-pari-20261218'


def sample_ball(rows, times):
    """Only interpolate between consecutive valid source frames (~30 Hz)."""
    ts = np.array([t for t,_ in rows])
    if not np.all(np.diff(ts)>0):
        raise ValueError('unsorted positions')
    result = []
    for t,j in zip(times,np.searchsorted(ts,times)):
        if j<len(rows) and abs(ts[j]-t)<1e-6:
            result.append(rows[j][1])
        elif (0<j<len(rows) and ts[j]-ts[j-1]<=.04 and
              rows[j-1][1] is not None and rows[j][1] is not None):
            frac = (t-ts[j-1])/(ts[j]-ts[j-1])
            a,b = np.array(rows[j-1][1]),np.array(rows[j][1])
            result.append((a+(b-a)*frac).tolist())
        else:
            result.append(None)
    return result


def sample_people(rows, times):
    # Offline smoothing of the 5 Hz foot detections within each half. There
    # are no persistent IDs in the source. Never move a player across the net.
    tracks = [[] for _ in range(4)]
    for t,people in rows:
        for i,side in ((0,-1),(2,1)):
            pts = sorted([[x,20-y] for x,y in people if (10-y)*side>0])
            if not pts or len(pts)>2:
                continue
            def cost(j,p):
                last = tracks[j][-1][1] if tracks[j] and t-tracks[j][-1][0]<.6 else (2.5+5*(j%2),10+side*5.)
                return float(np.linalg.norm(np.subtract(last,p)))
            if len(pts)==2:
                if cost(i,pts[1])+cost(i+1,pts[0])<cost(i,pts[0])+cost(i+1,pts[1]):
                    pts.reverse()
                for j,p in enumerate(pts,i):
                    tracks[j].append((t,p))
            else:
                j = min((i,i+1),key=lambda j:cost(j,pts[0]))
                tracks[j].append((t,pts[0]))
    feet = np.tile([5.,10.],(len(times),4,1))  # y=10 is hidden in both views.
    for i,track in enumerate(tracks):
        if not track:
            continue
        x,y = np.array([p for t,p in track]).T
        ts = np.array([t for t,p in track])
        j = np.searchsorted(ts,times)
        gap = np.minimum(abs(ts[j.clip(max=len(ts)-1)]-times),abs(ts[(j-1).clip(min=0)]-times))
        ok = gap<=.22
        feet[ok,i,0] = np.interp(times[ok],ts,x)
        feet[ok,i,1] = np.interp(times[ok],ts,y)
    return feet.tolist()


def reconstruct(scene, people, fps=50, seed=49307):
    times = np.arange(round((scene['end']-scene['start'])*fps))/fps+scene['start']
    xyz = sample_ball(scene['positions'],times)
    feet = sample_people(people,times)
    source = scene.get('source', 'PARI')
    if source not in ('PLAI', 'PARI'):
        raise ValueError('unexpected source camera')
    return dict(seed=seed,kind=source.lower()+'_reconstruction',fps=fps,xyz=xyz,feet=feet,
                start=scene['start'],end=scene['end'],synthetic=True,physicalCapture=False,
                scoreEligible=False,events=[],winner=None,source=f'offline monocular {source} reconstruction',
                coverage=dict(sourceFrames=len(scene['positions']),
                              sourcePositions=sum(p is not None for t,p in scene['positions']),
                              renderTicks=len(xyz),withBall=sum(p is not None for p in xyz),
                              fourPlayers=int((np.array(feet)[:,:,1]!=10).all(1).sum())))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--scene',type=Path,default=FIXTURE/'primary.scene.json')
    parser.add_argument('--people',type=Path,default=FIXTURE/'primary.enhanced.people.json')
    parser.add_argument('--mount',type=int,choices=[-1,1],default=1)
    parser.add_argument('--workers',type=int,choices=[1,2,3,4],default=1)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    clip = reconstruct(json.loads(args.scene.read_text()),json.loads(args.people.read_text()))
    print(clip['coverage'],flush=True)
    render_episode(args.out,clip,mount=args.mount,workers=args.workers)
    print(args.out,flush=True)
