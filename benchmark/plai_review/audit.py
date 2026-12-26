"""PLAI 219 only. Local, read-only timing audit after an independently sealed forecast."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmark.plai_blind.verify import _align, _validate
from swoosh500.scoreboard_transitions import transition

# 219: historical screening used 20 equally spaced samples at i * duration/21.
# The second set shifts games and points one column to the right. Coordinates
# come from scoreboard-219/calibration.json, in 3x OCR units of a 960px image.
DURATION = 2781.503033333333
HZ = 2
H, W = 96, 184
COLS = (401-360, 456-360, 511-360)
ROWS = (64-40, 104-40)
# (screen sample 1..20, column 0..2, row 0..1). These are glyph templates
# only. No score or event is supplied to the prediction process.
ANCHORS = {
    '0': [(1,0,0),(4,0,1),(9,1,0)],
    '1': [(2,0,0),(10,1,1),(11,1,0)],
    '2': [(7,0,1),(11,1,1),(13,1,0)],
    '3': [(3,0,0),(11,0,1),(14,1,0)],
    '4': [(4,0,0)], '5': [(5,0,0),(6,0,0),(7,0,0)],
    '6': [(8,0,0),(11,0,0),(14,0,0)],
    '15': [(3,1,0),(5,1,0),(6,1,1),(14,2,1),(16,2,1)],
    '30': [(4,1,0),(5,1,1),(13,2,0)],
    '40': [(1,1,0),(1,1,1),(2,1,0),(18,2,0)]
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def crops(path, duration):
    """Only the scoreboard ROI, in memory. No audio, metadata, player names or files."""
    vf = ('setpts=PTS-STARTPTS,fps=2,scale=1920:1080:flags=bilinear,'
          'crop=184:96:360:40,format=gray')
    cmd = ['ffmpeg','-nostdin','-v','error','-xerror','-protocol_whitelist','file,pipe',
           '-f','mov','-noautorotate','-i',str(path),'-map','0:v:0','-an','-sn','-dn',
           '-threads','2','-vf',vf,'-f','rawvideo','pipe:1']
    frames = np.empty((int(duration*HZ)+3,H,W),np.uint8)
    n = 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        try:
            while block := proc.stdout.read(H*W):
                if len(block)!=H*W or n>=len(frames):
                    raise ValueError('unexpected video length or partial frame')
                frames[n]=np.frombuffer(block,np.uint8).reshape(H,W)
                n+=1
            if proc.wait() or abs(n-duration*HZ)>1.5:
                raise ValueError('incomplete overlay decode')
        finally:
            if proc.poll() is None:
                proc.kill()
    return frames[:n]


def glyph(frame,col,row):
    # White text as in historical scoreboard-discovery/five.py. Reject
    # out-of-bounds or off-centre shapes including peripheral noise.
    x,y = COLS[col],ROWS[row]
    mask = frame[y-14:y+14,x-21:x+21]>185
    ys, xs = np.where(mask)
    if len(xs)<40 or len(xs)>520:
        return None
    x0,x1,y0,y1 = int(xs.min()),int(xs.max())+1,int(ys.min()),int(ys.max())+1
    width,height=x1-x0,y1-y0
    if not (12<=height<=26 and 5<=width<=39 and abs(x0+x1-42)<=10 and abs(y0+y1-28)<=8):
        return None
    a=mask[y0:y1,x0:x1]
    norm=a[np.ix_(np.arange(32)*height//32,np.arange(32)*width//32)]
    return width, norm


def templates(frames,duration):
    bank={}
    for label,positions in ANCHORS.items():
        samples=[]
        for index,col,row in positions:
            i=round(duration*index*HZ/21)
            # Median suppresses codec noise without interpolating missing digits.
            crop = np.median(frames[i-1:i+2],axis=0)
            g=glyph(crop,col,row)
            if g is not None and (g[0]>=24)==(len(label)==2):
                samples.append(g[1])
        if samples:
            bank[label]=np.array(samples)
    return bank


def identify(g,bank):
    if g is None:
        return None
    width,shape=g
    scores=[]
    for label,patterns in bank.items():
        if (len(label)==2) == (width>=24):
            scores.append((float((shape==patterns).mean(axis=(1,2)).max()),label))
    scores.sort(reverse=True)
    if len(scores)<2 or scores[0][0]<.90 or scores[0][0]-scores[1][0]<.065:
        return None
    return scores[0][1]


def state(frame,bank):
    def column(n):
        return tuple(identify(glyph(frame,n,r),bank) for r in (0,1))
    first=column(0)
    if not all(v in ('0','1','2','3','4','5','6') for v in first):
        return None
    layout=int(max(first)=='6' and min(first)<='4')
    games=column(1) if layout else first
    points=column(1+layout)
    if not all(v in ('0','1','2','3','4','5','6') for v in games):
        return None
    if not all(v in ('0','15','30','40') for v in points):
        return None
    # Unsupported tie-breaks, finished sets or partial reads are always unknown.
    g=tuple(map(int,games))
    if max(g)==6 and min(g)!=5:
        return None
    return layout,g,points


def changes(states):
    """Require three consecutive reads on both sides and no long gaps."""
    runs=[]
    current=None
    for i,s in enumerate(states):
        if s is None:
            current=None
        elif current is not None and current[2]==s:
            current[1]=i
        else:
            current=[i,i,s]
            runs.append(current)
    stable=[r for r in runs if r[1]-r[0]+1>=3]
    events=[]
    counts=Counter()
    for (a,b,before),(c,_,after) in zip(stable,stable[1:]):
        if before==after:
            continue
        # Disallow intervening uncertain states, lags >1.5 s or format changes.
        if c-b>3 or before[0]!=after[0] or any(s is not None for s in states[b+1:c]):
            counts['gapOrLayout']+=1
        elif transition(before[1:],after[1:]) is None:
            counts['notSinglePoint']+=1
        else:
            events.append({'t':c/HZ})
    return events,dict(stableRuns=len(stable),localTransitions=len(events),
                       longStaticRuns=sum((b-a)/HZ>=180 for a,b,_ in stable),
                       discontinuities=counts['gapOrLayout'],illegalChanges=counts['notSinglePoint'])


def visual_changes(frames):
    """Secondary, nonnumeric check for stable changes of the displayed glyphs.

    This can detect animation or graphics, and is never scored as a point.
    It has no templates, no fitted threshold and no access to prediction times.
    """
    n=len(frames)
    changes=np.zeros(n,dtype=np.int16)
    support=np.zeros(n,dtype=np.int16)
    for x in COLS:
        for y in ROWS:
            bits=frames[:,y-13:y+13,x-20:x+20]>185
            area=bits.sum(axis=(1,2))
            valid=(area>=50)&(area<=480)
            delta=np.count_nonzero(bits[1:]!=bits[:-1],axis=(1,2))
            steady=valid[1:] & valid[:-1] & (delta<=20)
            stable=steady[:-4]&steady[1:-3]&steady[3:-1]&steady[4:]
            support[3:-2]+=stable
            changes[3:-2]+=stable & (delta[2:-2]>=55)
    active=(support>=4)&(changes>=1)&(changes<=3)
    # Multiple cells may animate a fraction of a second apart. Count once.
    events=[]
    for i in np.flatnonzero(active):
        t=int(i)/HZ
        if not events or t-events[-1]['t']>2:
            events.append({'t':t})
    return events,int(np.sum(support>=4))


def review(frames,duration):
    """This function deliberately accepts no forecast, labels or event windows."""
    visual,stable=visual_changes(frames)
    bank=templates(frames,duration)
    # Partial template banks can force out-of-set glyphs into known classes.
    usable=set(bank)==set(ANCHORS)
    states=[state(f,bank) for f in frames] if usable else [None]*len(frames)
    # Exclude templates and surrounding samples from the time comparison.
    for index in range(1,21):
        i=round(duration*index*HZ/21)
        states[i-2*HZ:i+2*HZ+1]=[None]*(4*HZ+1)
    events,stats=changes(states)
    return events,visual,dict(visualChangeCandidates=len(visual),stableGlyphSamples=stable,
                       templateClasses=len(bank),templateBankComplete=usable,samples=len(states),
                       readableSamples=sum(s is not None for s in states),**stats)


def compare_times(events,points):
    # A player can update the display after play stops. No offset is fitted.
    # Every display update and every motion prediction may be used only once.
    def count(offset,tolerance):
        shifted=[{'t':p['t']+offset} for p in points]
        return sum(i is not None and j is not None for i,j in _align(events,shifted,tolerance))
    return dict(predictionWindows=len(points),
                withinOneSecond=count(0,1),minusOneToPlusFiveSeconds=count(2,3))


def timing_control(events, points, duration):
    """Cyclic time shifts keep spacing and event counts, unrelated to the display."""
    if not events or not points:
        return None
    observed = compare_times(events, points)['minusOneToPlusFiveSeconds']
    controls = []
    for k in range(1,21):
        shifted = sorted((p['t'] + duration*k/21) % duration for p in points)
        controls.append(compare_times(events,[{'t':t} for t in shifted])['minusOneToPlusFiveSeconds'])
    return dict(observed=observed, shifts=len(controls), shiftMedian=float(np.median(controls)),
                shiftMin=min(controls), shiftMax=max(controls),
                shiftsMeetingOrExceedingObserved=sum(x >= observed for x in controls))


def _sealed(forecast,expected_sha256):
    raw=forecast.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:
        raise ValueError('forecast digest mismatch')
    pred=json.loads(raw)
    _validate(pred,'prediction')
    if (pred.get('overlayMasked') is not True or pred.get('referenceProvided') is not False
            or pred.get('manual') is not False or abs(pred['duration']-DURATION)>1.5):
        raise ValueError('wrong source duration or unmasked forecast')
    return pred


def _timing(pred,events,visual,stats):
    return dict(schema='plai-overlay-timing-review-v1',**stats,**compare_times(events,pred['points']),
                visualTimingOnly=compare_times(visual,pred['points']),
                numericControl=timing_control(events,pred['points'],pred['duration']),
                visualControl=timing_control(visual,pred['points'],pred['duration']),
                sameVideoDigest=True,templateSource='same_recording',
                teamMappingVerified=False,referenceVerified=False,complete=False,
                scoreEligible=False,scoreCertified=False)


def audit_many(video, forecasts, source):
    """Verify every seal before reading a single overlay pixel. One shared review."""
    if source!='456242219' or not forecasts:
        raise ValueError('no supported layout or no forecasts')
    docs = [_sealed(path, seal) for path, seal in forecasts.items()]
    if not video.is_file() or video.suffix.lower() not in ('.mp4','.mov'):
        raise ValueError('missing video')
    digest = sha(video)
    duration = docs[0]['duration']
    if any(p['videoSha256']!=digest or p['duration']!=duration for p in docs):
        raise ValueError('video digest or duration mismatch')
    reviewed = review(crops(video.resolve(),duration),duration)
    if sha(video)!=digest or any(sha(path)!=seal for path, seal in forecasts.items()):
        raise ValueError('input changed during audit')
    return [_timing(p,*reviewed) for p in docs]


def audit(video,forecast,expected_sha256,source):
    return audit_many(video,{forecast:expected_sha256},source)[0]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('forecast',type=Path)
    parser.add_argument('--sha256',required=True)
    parser.add_argument('--source',required=True,choices=['456242219'])
    args=parser.parse_args()
    try:
        result=audit(args.video,args.forecast,args.sha256,args.source)
    except (ValueError,KeyError,TypeError,OSError,OverflowError):
        parser.exit(2,'Cannot validate sealed forecast, recording or layout. No audit result.\n')
    print(json.dumps(result,sort_keys=True,allow_nan=False))
