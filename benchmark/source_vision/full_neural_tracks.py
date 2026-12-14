"""Merge every CNN shard in original time order, run the existing 2D MHT
without resetting at shard boundaries. Archive all scored proposals separately;
bounded tracking input is 12 appearance leaders plus 4 raw-rank reserves."""
import base64,gzip,json,sys,shutil
from pathlib import Path
import numpy as np
from neural_mht_real import mht
from full_neural_inference import records,write

def run(root,archive,cam,out):
    out.mkdir(parents=True,exist_ok=True)
    parts=sorted([(json.loads(p.read_text()),p.parent) for p in root.rglob('manifest.json')],key=lambda q:q[0]['start'])
    if not parts:raise ValueError('no shards')
    cursor=0;prior=None;counts=dict(frames=0,candidates=0,scored=0,retainedForMHT=0)
    full=out/f'{cam}-scored.jsonl.gz'
    with gzip.open(full,'wt',compresslevel=3) as f:
        for m,d in parts:
            if m['camera']!=cam or m['start']!=cursor or m['weightHash']!=parts[0][0]['weightHash'] or m['total']!=parts[0][0]['total'] or m['fps']!=parts[0][0]['fps']:raise ValueError('shard metadata mismatch')
            if prior:
                for k in (str(cursor-1),str(cursor)):
                    if not prior['boundary'].get(k) or prior['boundary'][k]!=m['boundary'].get(k):raise ValueError('seam mismatch '+k)
            for q in records(d/'scored.jsonl.gz'):
                if q['frame']!=cursor or len(q['ball'])!=len(q['scores']) or len(q['ball'])!=len(q['emb']):raise ValueError('bad scored row')
                write(f,q);cursor+=1;counts['candidates']+=len(q['ball']);counts['scored']+=sum(s is not None for s in q['scores'])
            if cursor!=m['end']:raise ValueError('incomplete shard')
            prior=m
    if cursor!=parts[0][0]['total']:raise ValueError('incomplete full source')
    counts['frames']=cursor
    def stream():
        for q in records(full):
            cs=q['ball'];s=q['scores'];ranked=sorted(range(len(cs)),key=lambda i:-(s[i] if s[i] is not None else .5))
            ids=list(dict.fromkeys(ranked[:12]+list(range(min(4,len(cs))))));counts['retainedForMHT']+=len(ids)
            data=[]
            for i in ids:
                e=np.frombuffer(base64.b64decode(q['emb'][i]),dtype=np.int8).astype(float)/127 if q['emb'][i] else np.zeros(32)
                norm=np.linalg.norm(e)
                if norm:e/=norm
                data.append(dict(i=i,uv=np.asarray(cs[i][:2]),score=s[i] if s[i] is not None else .5,emb=e))
            yield q['frame'],q['t'],data
    chosen=mht(stream(),details=True)
    runs=[];last=None;runlen=0;maxrun=0
    with gzip.open(out/f'{cam}-ball.jsonl.gz','wt',compresslevel=3) as f:
        for q in records(full):
            c=chosen.get(q['frame']);idx=c['index'] if c else None
            if c and last and c['trackId']==last['trackId'] and q['frame']==last['frame']+1:runlen+=1
            elif c:runlen=1
            else:runlen=0
            maxrun=max(maxrun,runlen)
            last={**c,'frame':q['frame']} if c else None
            write(f,dict(frame=q['frame'],t=q['t'],readyAt=q['readyAt'],ball=[q['ball'][idx]] if c else [],sourceIndex=idx,trackId=c['trackId'] if c else None,identityCertified=False))
    for name in (f'{cam}-manifest.json',f'{cam}-audio.npz',f'{cam}-players.jsonl.gz'):
        if (archive/name).exists():shutil.copyfile(archive/name,out/name)
    report=dict(camera=cam,**counts,selected=len(chosen),longestSameIdRun=maxrun,longestSameIdSeconds=max(0,maxrun-1)/parts[0][0]['fps'],seamsVerified=len(parts)-1,modelHash=parts[0][0]['weightHash'],identityCertified=False,limitations=['Full inference over archived proposals, not full-frame neural detection.','Existing MHT with 12 neural leaders and 4 raw reserves; all scores archived. Selected same-ID runs are hypotheses, not certified true ball identity.','One fixed historical fold used across entire match; seven development rallies are not an independent test.'])
    (out/'track-report.json').write_text(json.dumps(report,indent=2));print('FULL_NEURAL_TRACK '+json.dumps(report),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
