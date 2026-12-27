"""Private post-seal 219 diagnostic. Never import this into forecasting.

Both bright active scores and dimmed finished sets share the same font.
Normalize each entire cell, retaining alignment and rejecting anything other
than a close anchor match. Development only, not independent match truth.
"""
from pathlib import Path
import json
import numpy as np
from . import audit, point_audit as point, referee


def _cells(frames):
    # Preserve the fixed 219 layout. A normalized bounding box can turn the
    # small superscript on the final display into a spurious ordinary numeral.
    raw = np.stack([frames[:,y-14:y+14,x-21:x+21]
                    for x in audit.COLS for y in audit.ROWS],axis=1)
    flat = raw.reshape(-1,28*42).astype(np.float32)
    base = np.median(flat,axis=1)
    peak = np.partition(flat,-48,axis=1)[:,-48]
    contrast = peak-base
    z = np.clip(((flat-base[:,None])/np.maximum(1,contrast[:,None])-.25)*2,0,1)
    z /= np.maximum(1,np.linalg.norm(z,axis=1))[:,None]
    scores = []
    for refs in audit.ANCHORS.values():
        keys = [6*round(audit.DURATION*k*audit.HZ/21)+2*c+r for k,c,r in refs]
        if not any(contrast[keys]>=80):
            raise ValueError('incomplete anchor bank')
        scores.append((z @ z[keys].T).max(axis=1))
    scores = np.stack(scores,axis=1)
    best = scores.max(axis=1)
    margin = best-np.partition(scores,-2,axis=1)[:,-2]
    values = np.array(list(audit.ANCHORS),dtype=object)[scores.argmax(axis=1)]
    values[(best<.95)|(margin<.075)|(contrast<80)]=None
    # Low similarity alone is insufficient to infer a zero. Only a pair of
    # absent cells bounded by lawful game completion and first point can reset.
    values[(best<.50)&(contrast<150)]=''
    return values.reshape(-1,3,2),raw


def _finish(states,raw):
    """Test compatibility with a terminal tiebreak graphic, not a point award.

    A split 7/6 graphic has a shifted large numeral and a small superscript.
    A 7 template is absent, so check morphology only and never add a label.
    """
    known = [i for i,s in enumerate(states) if s is not None and s[2] is not None]
    if not known or known[-1]+7>=len(states):
        return False
    i=known[-1]
    prior,games,points=states[i]
    if not prior or games!=(6,6) or states[i-2:i]!=[states[i]]*2:
        return False
    possible = [t for t in (0,1) if point.advance(((0,0),games,points),t,golden=True)[0][t]]
    if len(possible)!=1 or prior[possible[0]]!=6:
        return False
    winner=possible[0]
    def compatible(block):
        for row in (0,1):
            cell = np.median(block[:,2+row],axis=0)
            mask = cell>(np.median(cell)+np.percentile(cell,98))/2
            if mask[:12,29:].sum()<16 or mask[16:,29:].sum()>5:
                return False
            main = mask[4:24,8:23]
            if row==winner:
                # Horizontal top bar and a descending diagonal.
                if (main[:4].sum()<40 or main[8:12,:6].sum()>4
                        or main[16:,4:10].sum()<8 or main[16:,10:].sum()>5):
                    return False
            elif main[8:12].sum()<32 or main[:4].sum()>35 or main[-4:].sum()<25:
                return False
        return True
    return all(compatible(g) for g in np.array_split(raw[i+1:],3))


def decode(frames,duration):
    if (not np.isfinite(duration) or abs(duration-audit.DURATION)>.01
            or frames.shape!=(round(duration*audit.HZ),audit.H,audit.W) or frames.dtype!=np.uint8):
        raise ValueError('expected 219 crops')
    cells,raw = _cells(frames)
    states = [point._state([tuple(col) for col in row]) for row in cells]
    reset = ((),(0,0),None)
    opening = next((i for i,s in enumerate(states) if s!=reset),len(states))
    zero = ((),(0,0),('0','0'))
    compatible = (6<=opening<=len(states)-3 and states[opening:opening+3]==[states[opening]]*3
                  and states[opening] is not None and point._winner(zero,states[opening]) is not None)
    finish = _finish(states,raw)
    # Exclude every anchor and 2.5 s either side, just as in point_audit.
    for k in range(1,21):
        j = round(audit.DURATION*k*audit.HZ/21)
        states[j-5:j+6]=[None]*11
    events,stats = point._changes(states)
    # A later explicit rollback contradicts a local award. Suppress both
    # directions of such a reversal rather than reporting the forward half.
    keep = []
    for event in events:
        i = round(event['t']*audit.HZ)
        j = i+1
        while j<len(states) and states[j]==states[i]:
            j+=1
        if j<len(states) and states[j] is not None and point._winner(states[j],states[i]) is not None:
            before = next((s for s in reversed(states[max(0,i-3):i]) if s),None)
            if before:
                stats['goldenPoints']-=int(before[2]==('40','40'))
                stats['tieBreakPoints']-=int(before[1]==(6,6))
                stats['setChanges']-=int(before[0]!=states[i][0])
            continue
        keep.append(event)
    stats['suppressedRollbacks']=len(events)-len(keep)
    stats['localTransitions']=len(keep)
    return keep,dict(samples=len(states),readableSamples=sum(s is not None and s[2] is not None for s in states),
                     openingZeroCompatible=compatible,terminalTieGraphicCompatible=finish,
                     zeroStartVerified=False,finishVerified=False,referenceVerified=False,
                     teamMappingVerified=False,complete=False,scoreEligible=False,scoreCertified=False,**stats)


def review(video,manifest):
    """Validate the requested forecast set before reading any private pixels. Aggregates only."""
    video,manifest = Path(video),Path(manifest)
    original = manifest.read_bytes()
    items = json.loads(original)['forecasts']
    base = {'rally','joint','drive','tempo','react'}
    valid = [{'transfer'}]
    for names in (base,{'rally'}):
        for extra in (set(),{'transfer'},{'transfer','extended'},
                      {'transfer','extended','partners','position'}):
            valid.append(names|extra)
    if set(items) not in valid:
        raise ValueError('missing or unexpected sealed forecasts')
    files = [(manifest.parent/(k+'.json'),v['predictionSha256']) for k,v in items.items()]
    docs = [referee._load(path,seal) for path,seal in files]
    digest = referee.PINS[referee.TEST][0]
    if (audit.sha(video)!=digest or any(d['method']!='plai-'+('transfer' if k=='extended' else k)+'-v1' or
            abs(d['duration']-audit.DURATION)>.01 for d,k in zip(docs,items))):
        raise ValueError('incorrect recording or forecast')
    frames = audit.crops(video,audit.DURATION)
    events,stats = decode(frames,audit.DURATION)
    old,visual,_ = audit.review(frames,audit.DURATION)
    from . import journal
    histories = journal.summary(frames,audit.DURATION,docs)
    reports = [referee._compare(d,events,old,visual) for d in docs]
    if (manifest.read_bytes()!=original or audit.sha(video)!=digest
            or any(audit.sha(p)!=s for p,s in files)):
        raise ValueError('inputs changed during review')
    return dict(schema='plai-coverage-review-v1',ocr=stats,reports=reports,journal=histories,
                developmentOnly=True,referenceVerified=False,scoreCertified=False)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('manifest',type=Path)
    args = parser.parse_args()
    print(json.dumps(review(args.video,args.manifest),allow_nan=False))
