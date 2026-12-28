"""Provisional floor-impact cues on masked red-court source tracks at 30 Hz.

The image of the ball can keep moving *down* after a bounce towards the
camera. Look instead for an abrupt upward impulse between two compatible
curved paths. A single view cannot conclusively distinguish a floor contact,
a racket hit and a wall rebound. No team, winner or legal point is inferred.
"""
import argparse
from collections import deque
from itertools import chain
import json
from pathlib import Path

import numpy as np

HZ = 30
WINDOW = 8
PEAK = 3
MAX_SPARSE_WAIT = 5


def floor_half(x, y):
    """Approximate visible court in 960x540. Abstain around the net and glass."""
    # Wall bases on the far end, net and near service line span ~200, 340,
    # 700 px, respectively. Allow for camera roll and increasing scale.
    h = y+.012*(x-477)
    if h < 78 or abs(x-477) > 23+.91*h or abs(h-153) <= 10:
        return None
    return 'near' if h > 153 else 'far'


def fit(dt, points, side_scale):
    """Continuous piecewise quadratic, shared intercept, weak curvature prior."""
    left = np.minimum(dt,0.)
    right = np.maximum(dt,0.)
    basis = np.column_stack((np.ones(len(dt)),left,right,.5*left**2,.5*right**2))
    # Weight the local slopes more strongly than distant points and limit
    # distortions due to a spurious detection at a contact.
    weight = 1/(1+(dt/6)**2)
    ridge = np.diag([0.,0.,0.,4.,4.])
    valid = np.ones(len(dt),dtype=bool)
    for step in range(3):
        matrix = (basis.T * (weight*valid))
        coeff = np.linalg.solve(matrix@basis+ridge,matrix@points)
        err = np.linalg.norm(points-basis@coeff,axis=1)
        if step == 2:
            break
        worst = np.argmax(err*valid)
        if err[worst] < 2.7*side_scale:
            break
        valid[worst] = False
        if valid.sum() < 7:
            return
    before,after = dt[valid & (dt<-.15)],dt[valid & (dt>.15)]
    if (len(before) < 3 or len(after) < 3 or before[0] > -3 or after[-1] < 3
            or before[-1] < -3.5 or after[0] > 3.5
            or np.max(np.diff(dt[valid])) > 4):
        return
    (x,y),v0,v1,a0,a1 = coeff
    s0,s1 = np.linalg.norm(v0),np.linalg.norm(v1)
    if (not 73 < y < 538 or not 2 < x < 958 or
            abs(x-477) > 40+.94*y or max(s0,s1)>60 or min(s0,s1)<.48):
        return
    # Retained speed along the floor is typically less than the entry speed.
    # Approximate the image of an upward impulse by the local vertical:
    # projected uprights fan out toward the top of this downward-facing view.
    jump = .84*v0[1]-v1[1]
    lateral = v1[0]-.84*v0[0]-jump*(x-480)/(1360-y)
    if (jump < max(1.65,.015*(y+28),.45*abs(v0[1])) or
            abs(lateral) > 1.05+.19*abs(v0[0])+.115*jump):
        return
    if v0[0]*v1[0] < 0 and min(abs(v0[0]),abs(v1[0]))>1.9:
        return
    # Avoid rewarding impossible curvature used to explain a track switch.
    limit = .7+.004*y+.07*max(s0,s1)
    if max(np.linalg.norm(a0),np.linalg.norm(a1)) > limit or min(a0[1],a1[1]) < -.4:
        return
    rms = np.sqrt(np.mean(err[valid]**2))
    if rms > 1.6*side_scale or max(err[valid]) > 3.2*side_scale:
        return
    # The impulse must improve on a smooth through-flight with no contact.
    t = dt[valid]
    smooth = np.column_stack((np.ones(len(t)),t,t*t))
    obs = points[valid]
    residual = obs-smooth@np.linalg.lstsq(smooth,obs,rcond=None)[0]
    original = np.sqrt(np.mean(residual[:,1]**2))
    if original < max(.75*side_scale,1.25*rms):
        return
    quality = (original-rms)/(side_scale+rms) * valid.sum()/len(valid)**.5
    return quality,x,y,v0,v1,jump,rms,valid


def candidate(i, window):
    """Search for a subframe contact at most half a frame from integer i."""
    frames = np.array([p[0] for p in window])
    offsets = frames-i
    j = int(np.searchsorted(offsets,0))
    if j<3 or len(frames)-j<3:
        return
    k = int(np.searchsorted(offsets,1))
    if len(frames)-k<3 or offsets[j-1]<-4 or offsets[k]>4:
        return
    points = np.array([p[1:] for p in window])
    y = points[:,1]
    # A cheap secant test eliminates most monotone flight segments. A
    # tolerance permits the contact pixel itself to be absent.
    rise = (y[j-1]-y[j-3])/(frames[j-1]-frames[j-3])
    fall = (y[k+2]-y[k])/(frames[k+2]-frames[k])
    if rise-fall < .45 or max(y[j-1:k+1]) < 68:
        return
    scale = .65+.002*max(y[j-1:k+1])
    best = None
    for delta in (0., -1/3, 1/3):
        result = fit(offsets-delta, points, scale)
        if result is not None and (best is None or result[0]>best[0]):
            best = (*result,delta)
    if best is None:
        return
    quality,x,y,v0,v1,jump,rms,valid,delta = best
    # Strength is a fit ranking for local duplicate removal, not a probability.
    return dict(frame=i, t=round((i+delta)/HZ,6), x=round(float(x),3),
                y=round(float(y),3), bounceSide=floor_half(x,y),
                preVelocity=v0.round(3).tolist(), postVelocity=v1.round(3).tolist(),
                impulse=round(float(jump),3), residual=round(float(rms),3),
                supportFrames=frames[valid].tolist(), strength=round(float(quality),4),
                provenance='source_floor_candidate', scoreEligible=False)


def last_bounce(events, t, available_at):
    """Last candidate close to a proposed end and already available.

    A net-band candidate with an unknown half supersedes an older landing.
    A caller must not turn this cue alone into a point.
    """
    return max((p for p in events
                if p['provenance'] == 'source_floor_candidate'
                and p['scoreEligible'] is False
                and t-1. <= p['t'] <= t+.35 and p['availableAt'] <= available_at),
               key=lambda p:p['t'], default=None)


def detect(rows, *, clock_frames=None):
    """Run in sparse mode, or replay completed frame ticks including misses.

    clock_frames counts actual decoded input frames, including the tracker's
    delay. Supply it only with complete logs. At input frame k the dense
    replay knows all detections and absences through k-lag, never later.
    In sparse mode the next actual packet supplies the watermark instead.
    """
    if clock_frames is not None and (type(clock_frames) is not int or clock_frames < 0):
        raise ValueError('Invalid input frame count')
    context = deque()
    pending = deque()
    previous = -1
    lag = None
    end = object()
    for row in chain(rows, (end,)):
        if row is end:
            if lag is None or clock_frames is None:
                break
            frame = clock_frames-1-lag
        else:
            frame,ready = row['frame'],row['readyFrame']
            x,y = row['x'],row['y']
            if (type(frame) is not int or type(ready) is not int or frame<=previous or
                    ready-frame not in (12,15) or lag not in (None,ready-frame) or
                    (clock_frames is not None and ready>=clock_frames) or
                    not 0<=x<960 or not 0<=y<540 or not abs(row['t']-frame/HZ)<1e-6 or
                    (x<337 and y<153) or (x>=623 and y<83) or
                    row.get('provenance')!='source_candidate' or row.get('scoreEligible') is not False):
                raise ValueError('Expected an ordered track with a fixed 12 or 15 frame delay')
            lag = ready-frame
        # Skip the middle of long gaps only after all prior windows expire.
        stop = min(frame,previous+2*(WINDOW+PEAK))
        ticks = chain(range(previous+1,stop+1), (frame,) if stop < frame else ())
        for tick in ticks:
            if tick == frame and row is not end:
                context.append((tick,x,y))
            while context and context[0][0]<tick-2*WINDOW:
                context.popleft()
            i = tick-WINDOW
            if len(context)>=7:
                result = candidate(i,context)
                if result is None and len(context)>8:
                    # Side glass can truncate either arc immediately after
                    # contact. A shorter window still needs both slopes.
                    core = [p for p in context if abs(p[0]-i)<=5]
                    if len(core)>=7 and len(core)<len(context):
                        result = candidate(i,core)
                if result is not None:
                    pending.append(result)
            while pending and pending[0]['frame']<i-2*PEAK:
                pending.popleft()
            if pending:
                best = max(pending,key=lambda p:p['strength'])
                # Sparse packets provide no clock during a dropout. A later
                # packet can release a short-delayed proposal, never backdate
                # it. Drop stale proposals and never flush unfinished windows.
                delay = 0 if clock_frames is not None else frame-tick
                if best['frame']==i-PEAK and delay<=MAX_SPARSE_WAIT:
                    release = tick+lag+delay
                    yield dict(best, readyFrame=release, availableAt=release/HZ)
        previous = frame


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('track',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--clock-frames', type=int,
                        help='Replay complete logs with this many decoded frames including misses')
    args = parser.parse_args()
    with args.track.open() as src,args.output.open('x') as dest:
        for event in detect(map(json.loads,src),clock_frames=args.clock_frames):
            print(json.dumps(event,allow_nan=False),file=dest)
