"""Join archived source pixels to source hypotheses; never fabricate virtual pixel evidence."""
import argparse,gzip,json,math,shutil
from collections import defaultdict,Counter
from pathlib import Path

def records(p):
    with gzip.open(p,'rt') as f:
        for l in f:yield json.loads(l)

def match(row,uv):
    ids=[i for i,c in enumerate(row['ball']) if math.dist(c[:2],uv)<=.002]
    if len(ids)!=1:return None
    i=ids[0];s=row['scores'][i]
    if s is None or not math.isfinite(s) or not 0<=s<=1:return None
    return dict(frame=row['frame'],index=i,score=s,sourceReadyAt=row['readyAt'])

def run(archive,panasonic,gopro,out):
    journal=archive/'source-and-virtual.jsonl.gz'
    manifest=json.loads((archive/'source-manifest.json').read_text())
    targets=[defaultdict(list),defaultdict(list)]; counts=Counter(); scores={}
    for r in records(journal):
        p=r.get('modes',{}).get('rate-aware',{}).get('source') or {};p=p.get('p')
        if not p:continue
        counts['source']+=1
        if p.get('source')!='two_source_rays':continue
        for i,k,u in [(0,'frame','a'),(1,'gopro_frame','b')]:
            if isinstance(p.get(k),int) and isinstance(p.get(u),list) and len(p[u])==2:targets[i][p[k]].append((r['frame'],p[u]))
    for i,filename in enumerate((panasonic,gopro)):
        for row in records(filename):
            if row['frame'] not in targets[i]:continue
            for fr,uv in targets[i][row['frame']]:
                q=match(row,uv)
                if q is not None:scores.setdefault(fr,{})[i]=q;counts['matched_'+str(i)]+=1
        print('SOURCE_SCORE_CAMERA',i,dict(counts),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    with gzip.open(out/'source-and-virtual.jsonl.gz','wt',compresslevel=3) as f:
        for r in records(journal):
            q=scores.get(r['frame'],{})
            if len(q)==2:
                p=r['modes']['rate-aware']['source']['p']
                # Offline source clock alignment, not product-camera pixel scores.
                p['sourceNeuralPrior']=dict(kind='archived_source_pair_prior',sourceFrame=r['frame'],readyAt=p['readyAt'],sources=[dict(camera='panasonic',**q[0]),dict(camera='gopro',**q[1])],score=(q[0]['score']+q[1]['score'])/2,certified=False)
                counts['paired']+=1
            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n');counts['frames']+=1
    if counts['frames']!=manifest['frames']:raise ValueError('incomplete source archive')
    shutil.copyfile(archive/'source-manifest.json',out/'source-manifest.json')
    (out/'source-prior-report.json').write_text(json.dumps(dict(counts),indent=2));print('SOURCE_PRIOR_REPORT',dict(counts),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','panasonic','gopro','out'):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.archive,a.panasonic,a.gopro,a.out)
