"""Research-only, detector-independent adapter to the measured mono tracker.

The existing classical candidate array is preserved in the provenance.
Neural detections are image measurements, not inferred hidden observations.
No labels, winners, second camera or calibration enter this adapter.
"""
import math
from stationary_context import annotate,ordered

def finite(x):return isinstance(x,(int,float)) and math.isfinite(x)

def fuse(frame,neural,cap=24,mode='hybrid'):
    if mode not in ('hybrid','classical','neural','hybrid_motion','neural_motion'):raise ValueError('bad mode')
    motion=mode.endswith('_motion');base=mode.removesuffix('_motion')
    if not isinstance(cap,int) or cap<1:raise ValueError('bad cap')
    if neural['frame']!=frame['frame'] or abs(neural['t']-frame['t'])>1e-6:raise ValueError('clock/frame mismatch')
    classic=frame['candidates']
    boxes=[]
    for n in neural['detections']:
        if not all(finite(n.get(k)) for k in ('x','y','w','h','confidence')):raise ValueError('invalid detection')
        if not 0<=n['confidence']<=1 or min(n['w'],n['h'])<=0:raise ValueError('invalid box')
        if n['confidence']>=.25:boxes.append(n)
    boxes=(ordered(boxes) if motion else sorted(boxes,key=lambda n:-n['confidence']))[:3]
    rows=[];provenance=[];used=set()
    def add(p,src):
        if len(rows)>=cap:return
        if not all(finite(x) for x in p):raise ValueError('bad image candidate')
        rows.append(list(p));provenance.append(src)
    if base!='classical':
        # Keep the best independent neural center, and promote at most two
        # nearby classical measurements. Do not average or synthesize pixels.
        for n in boxes:
            xy=[n['x'],n['y']]
            close=sorted(((math.dist(xy,p[:2]),i) for i,p in enumerate(classic)),key=lambda x:x[0])
            radius=max(3.,min(10.,.5*max(n['w'],n['h'])))
            near=[(d,i) for d,i in close if d<=radius]
            if base=='neural' or not near or near[0][0]>1.5:
                add([*xy,n['w']*n['h']],dict(kind='neural_box',confidence=n['confidence'],box=n,areaKind='box'))
            if base=='hybrid':
                for d,i in near[:2]:
                    if i in used:continue
                    used.add(i)
                    add(classic[i],dict(kind='classical_near_neural',classicIndex=i,confidence=n['confidence'],distance=d,box=n,areaKind='mask'))
    if base!='neural':
        for i,p in enumerate(classic):
            if i not in used:add(p,dict(kind='classical',classicIndex=i,areaKind='mask'))
    return {**frame,'candidates':rows,'candidateProvenance':provenance,'detectorMode':mode}

def prepare(raw,pred,mode,cap=24):
    if raw['camera']!=pred['camera'] or raw['calibration_size']!=pred['calibration_size'] or abs(raw['fps']-pred['fps'])>1e-6:
        raise ValueError('camera/calibration mismatch')
    ps={s['id']:s for s in pred['segments']}
    out={**raw,'segments':[]}
    for s in raw['segments']:
        if s['id'] not in ps:continue
        pr=ps[s['id']]
        if len(pr['frames'])!=len(s['frames']):raise ValueError('incomplete prediction window')
        neural_frames=annotate(pr['frames']) if mode.endswith('_motion') else pr['frames']
        out['segments'].append({**s,'frames':[fuse(f,n,cap,mode) for f,n in zip(s['frames'],neural_frames)]})
    if not out['segments'] or len(out['segments'])!=len(ps):raise ValueError('missing source segment')
    return out
