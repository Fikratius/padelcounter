"""Private 219 post-seal scoreboard audit. Never import into inference or training.

Only call after audit._sealed on every forecast and matching the video digest.
Inputs are audit.crops and duration. Events identify screen rows, not athletes.
Neither timestamps nor row labels should leave the private audit process.
"""
from collections import Counter

import numpy as np

from swoosh500.scoreboard_rules import advance
from .audit import ANCHORS, COLS, ROWS, H, W, HZ, DURATION


def _shape(frame,col,row):
    """Contrast-ramped glyph, centered without stretching different characters."""
    x,y = COLS[col],ROWS[row]
    crop = frame[y-14:y+14,x-21:x+21]
    mask = crop>180
    if mask.sum()<=4:
        return ''  # visually blank is distinct from an unreadable glyph
    ys, xs = np.flatnonzero(mask.sum(1)>=2), np.flatnonzero(mask.sum(0)>=2)
    if not len(ys) or not len(xs):
        return None
    a,b,c,d = int(ys[0]),int(ys[-1])+1,int(xs[0]),int(xs[-1])+1
    h,w = b-a,d-c
    if not (11<=h<=27 and 4<=w<=40 and abs(c+d-42)<=12 and abs(a+b-28)<=9
            and 36<=mask.sum()<=530):
        return None
    z = np.zeros((30,44),dtype=np.float32)
    i,j = 15-h//2,22-w//2
    z[i:i+h,j:j+w] = np.clip(crop[a:b,c:d].astype(np.float32)-145,0,80)
    # A one-pixel blur tolerates H.264 edge jitter, but preserves internal holes.
    s = 4*z[1:-1,1:-1]+z[1:-1,:-2]+z[1:-1,2:]+z[:-2,1:-1]+z[2:,1:-1]
    return w,s/np.linalg.norm(s)


def _bank(frames,duration):
    bank = {}
    for label,samples in ANCHORS.items():
        for k,col,row in samples:
            f = round(duration*k*HZ/21)
            g = _shape(frames[f],col,row)
            if isinstance(g,tuple) and (g[0]>=24)==(len(label)==2):
                bank.setdefault(label,[]).append(g[1])
    return {key:np.stack(values) for key,values in bank.items()}


def _read(shape,bank):
    if not isinstance(shape,tuple):
        return shape
    width,z = shape
    scores = sorted(((float(np.sum(z*v,axis=(1,2)).max()),k) for k,v in bank.items()
                     if (width>=24)==(len(k)==2)),reverse=True)
    if len(scores)<2 or scores[0][0]<.92 or scores[0][0]-scores[1][0]<.03:
        return None
    return scores[0][1]


DIGITS = frozenset('0123456')


def _state(columns):
    prior = ()
    first = columns[0]
    if not all(v in DIGITS for v in first):
        return None
    games = tuple(map(int,first))
    if max(games)==6 and min(games)<=4:
        prior = games
        if not all(v in DIGITS for v in columns[1]):
            return None
        games = tuple(map(int,columns[1]))
        if max(games)==6 and min(games)<=4:
            return None  # another column would be outside the calibrated crop
    points = columns[2 if prior else 1]
    if points==('',''):
        return prior,games,None
    allowed = DIGITS if games==(6,6) else ('0','15','30','40')
    if all(v in allowed for v in points):
        return prior,games,points
    return None


def _winner(before,after):
    """Exactly one legal point, golden at deuce. Check actual prior set digits."""
    prev,games,points = before
    if points is None or after[2] is None:
        return None
    possible = []
    for team in (0,1):
        sets,g,p = advance(((0,0),games,points),team,golden=True)
        completed = prev
        if any(sets):
            if prev:
                continue
            finished = list(games)
            finished[team]+=1
            completed = tuple(finished)
        if (completed,g,p)==after:
            possible.append(team)
    return possible[0] if len(possible)==1 else None


def _changes(states):
    runs = []
    for i,state in enumerate(states):
        if state is None:
            continue
        if runs and runs[-1][2]==state and runs[-1][1]==i-1:
            runs[-1][1]=i
        else:
            runs.append([i,i,state])
    stable = [r for r in runs if r[1]-r[0]>=2]

    def close(a,b):
        return b[0]-a[1]<=3 and all(v is None for v in states[a[1]+1:b[0]])

    counts = Counter()
    for a,b,c in zip(stable,stable[1:],stable[2:]):
        if b[2][2] is None and close(a,b) and close(b,c) and b[2][1]!=(6,6):
            zero = (*b[2][:2],('0','0'))
            if _winner(a[2],zero) is not None and _winner(zero,c[2]) is not None:
                b[2]=zero
                counts['blankResets']+=1
    events = []
    for a,b in zip(stable,stable[1:]):
        before,after = a[2],b[2]
        if before==after:
            continue
        if not close(a,b):
            counts['gaps']+=1
            continue
        team = _winner(before,after)
        if team is None:
            counts['unresolved']+=1
            continue
        events.append(dict(t=b[0]/HZ,team=team))
        counts['goldenPoints']+=int(before[2]==('40','40'))
        counts['tieBreakPoints']+=int(before[1]==(6,6))
        counts['setChanges']+=int(before[0]!=after[0])
    return events,dict(stableRuns=len(stable),localTransitions=len(events),
                       **{k:counts[k] for k in ('blankResets','gaps','unresolved',
                                               'goldenPoints','tieBreakPoints','setChanges')})


def decode(frames,duration):
    """Read an already sealed run's private 219 crop. No forecast accepted."""
    if (not np.isfinite(duration) or abs(duration-DURATION)>1.5
            or frames.shape[1:]!=(H,W) or frames.dtype!=np.uint8 or abs(len(frames)-duration*HZ)>1.5):
        raise ValueError('unexpected 219 duration or crop')
    # Median of three consecutive frames without modifying the audit input.
    smooth = frames.copy()
    for start in range(1,len(frames)-1,128):
        stop = min(len(frames)-1,start+128)
        a,b,c = frames[start-1:stop-1],frames[start:stop],frames[start+1:stop+1]
        smooth[start:stop] = np.maximum(np.minimum(a,b),np.minimum(np.maximum(a,b),c))
    bank = _bank(smooth,duration)
    usable = set(bank)==set(ANCHORS)
    states = [None]*len(frames)
    excluded = set()
    for k in range(1,21):
        i = round(duration*k*HZ/21)
        excluded.update(range(i-2*HZ-1,i+2*HZ+2))  # include filtering support
    if usable:
        for i,frame in enumerate(smooth):
            if i not in excluded:
                columns = [tuple(_read(_shape(frame,c,r),bank) for r in range(2)) for c in range(3)]
                states[i] = _state(columns)
    events,stats = _changes(states)
    return events,dict(samples=len(states),templateClasses=len(bank),templateBankComplete=usable,
                       readableSamples=sum(s is not None and s[2] is not None for s in states),
                       teamMappingVerified=False,referenceVerified=False,scoreEligible=False,
                       scoreCertified=False,complete=False,**stats)
