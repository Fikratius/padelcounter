"""Bounded streaming stereo: never resets camera time at chunk boundaries."""
import gzip,json,itertools,sys
from pathlib import Path
from collections import deque
import numpy as np
from stereo import ROOT,load,reconstruct
from audio_sync import estimate,offset_function
def records(path):
    with gzip.open(path,'rt') as f:
        for line in f:yield json.loads(line)
def chunks(it,size=500,overlap=3):
    left=[];pending=list(itertools.islice(it,size+overlap))
    while pending:
        central=pending[:size]
        yield left+pending,len(left),len(central)
        left=central[-overlap:]
        pending=pending[size:]+list(itertools.islice(it,size))
def run(a_dir,b_dir,out):
    out.mkdir(parents=True,exist_ok=True)
    am=load(a_dir/'panasonic-manifest.json');bm=load(b_dir/'gopro-manifest.json')
    ap=a_dir/'panasonic-audio.npz';bp=b_dir/'gopro-audio.npz'
    anchors=[]
    if ap.exists() and bp.exists():
        with np.load(ap) as a,np.load(bp) as b:anchors=estimate(a['rms'],b['rms'])
    off=offset_function(anchors)
    cal=[{k:np.asarray(v) for k,v in x.items()} for x in load(ROOT/'calibration.json')]
    ar=records(a_dir/'panasonic-ball.jsonl.gz');br=records(b_dir/'gopro-ball.jsonl.gz')
    q=deque();nxt=next(br,None);frames=0;paired=0;last=None
    with gzip.open(out/'source.jsonl.gz','wt',compresslevel=3) as f:
        for context,left,n in chunks(ar):
            lo=context[0]['t']-3.5;hi=context[-1]['t']+3.5
            while q and q[0]['t']<lo:q.popleft()
            while nxt is not None and nxt['t']<=hi:
                if nxt['t']>=lo:q.append(nxt)
                nxt=next(br,None)
            aa=[x['ball'] for x in context];ta=[x['t'] for x in context];ia=[x['frame'] for x in context]
            if q:
                bb=[x['ball'] for x in q];tb=[x['t'] for x in q];ib=[x['frame'] for x in q]
                rows,_=reconstruct(aa,bb,ta,tb,cal,off,am['fps'],ia,ib)
            else:rows=[dict(t=x['t'],frame=x['frame'],candidates=[]) for x in context]
            for row in rows[left:left+n]:
                if row['frame']!=frames or last is not None and row['t']<=last:raise ValueError('timeline gap or duplicate')
                f.write(json.dumps(row,separators=(',',':'))+'\n');frames+=1;paired+=bool(row['candidates']);last=row['t']
            if frames%10000==0:print('STEREO_PROGRESS '+json.dumps({'frames':frames,'paired':paired}),flush=True)
    if frames!=am['decoded']:raise ValueError('source frame count mismatch')
    report=dict(frames=frames,paired_frames=paired,duration=am['duration'],sourceDelay=3/am['fps']+1/bm['fps'],audioAnchors=anchors,clockCertified=False,sourceCoverageCertified=False,panasonic=am,gopro=bm)
    (out/'source-manifest.json').write_text(json.dumps(report,indent=2))
    print('FULL_STEREO '+json.dumps({k:v for k,v in report.items() if k not in ('panasonic','gopro')}),flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
