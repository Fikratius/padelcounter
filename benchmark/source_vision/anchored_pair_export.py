"""Conservative gap filling with actual raw-pixel pairs, anchored to
existing source associations. Agreement is not independent truth."""
import argparse,gzip,json,math
from pathlib import Path
from collections import Counter
from terminal_ray_recovery import records

def compatible(p,q):
    return p['gopro_frame']==q['gopro_frame'] and math.dist(p['a'],q['a'])<=1 and math.dist(p['b'],q['b'])<=1 and math.dist(p['xyz'],q['xyz'])<=.25

def accept(w,old):
    # Groups are sorted by capture frame; preserve breaks between fragments.
    groups=[];cur=[]
    for p in sorted(w['paths'],key=lambda p:p['frame']):
        if cur:
            dt=(p['frame']-cur[-1]['frame'])/50
            if dt>.10+1e-8 or math.dist(p['xyz'],cur[-1]['xyz'])>45*dt+.15:
                groups.append(cur);cur=[]
        cur.append(p)
    if cur:groups.append(cur)
    out={};stats=Counter()
    for g in groups:
        anchors=[p for p in g if p['frame'] in old]
        good=[p for p in anchors if compatible(p,old[p['frame']])]
        if len(good)<3 or len(good)!=len(anchors):
            stats['rejectedFragment']+=1;stats['rejectedNew']+=len(g)-len(anchors);continue
        for p in g:
            if p['frame'] in old:continue
            if min(abs(p['frame']-q['frame']) for q in good)>5:
                stats['farFromAnchor']+=1;continue
            if p['neuralCue']<0:
                stats['lowCue']+=1;continue
            q=dict(p,identityCertified=False,calibrationCertified=False,scoreEligible=False)
            out[p['frame']]=q;stats['added']+=1
    return out,dict(stats)

def run(base,report,out):
    data=json.loads(report.read_text())
    windows=[w for w in data['windows'] if w['id']<100]
    old={}
    for r in records(base/'source-and-virtual.jsonl.gz'):
        if r['t']>max(w['end'] for w in windows):break
        if any(w['start']<=r['t']<=w['end'] for w in windows):
            p=(r['modes']['rate-aware'].get('source') or {}).get('p')
            if p:old[r['frame']]=p
    additions={};summary=[]
    for w in windows:
        q,s=accept(w,old);additions.update(q)
        summary.append(dict(id=w['id'],start=w['start'],end=w['end'],counts=s,frames=sorted(q)))
    out.mkdir(parents=True,exist_ok=True)
    count=0
    with gzip.open(out/'source-and-virtual.jsonl.gz','wt',compresslevel=3) as f:
        for i,r in enumerate(records(base/'source-and-virtual.jsonl.gz')):
            if i!=r['frame']:raise ValueError('frame gap')
            if i in additions:
                m=r['modes']['rate-aware']
                if m.get('source'):raise ValueError('overwrite')
                m['source']={'p':additions[i]};count+=1
            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    m=json.loads((base/'source-manifest.json').read_text())
    assert i+1==m['frames'] and count==len(additions)
    m.update(anchoredPairDiagnostic=True,sourceCoverageCertified=False)
    (out/'source-manifest.json').write_text(json.dumps(m,indent=2))
    q=dict(frames=i+1,added=count,windows=summary,scoreEligible=False)
    (out/'report.json').write_text(json.dumps(q,indent=2));print(json.dumps(q),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('base','report','out'):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.base,a.report,a.out)
