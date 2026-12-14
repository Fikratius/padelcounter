"""Cross-check additional stereo candidates with independent selected mono tracks.
No manual coordinate marks participate in the filter. Grading occurs afterwards."""
import argparse,json,math,gzip
from collections import Counter
from pathlib import Path
from terminal_ray_recovery import records
from stereo import ROOT,load

def agrees(p,q):
    return p['frame']==q['frame'] and p['gopro_frame']==q['gopro_frame'] and p['rawIndices']==q['rawIndices'] and math.dist(p['xyz'],q['xyz'])<.001

def mono(file,wanted):
    out={}
    for r in records(file):
        n=r['frame']
        if n>max(wanted):break
        if n in wanted and r.get('ball'):out[n]=r['ball'][0][:2]
    return out

def grade(rows,marks):
    out={}
    for i,(cam,fr,uv) in enumerate([('panasonic','frame','a'),('gopro','gopro_frame','b')],1):
        ix={}
        for q in rows.values():ix.setdefault(q[fr],[]).append(q[uv])
        c=Counter(correct=0,wrong=0,missing=0)
        for n,x,y in marks[str(i)]:
            v=ix.get(n,[])
            c['missing' if not v else 'correct' if min(math.dist((x,y),z) for z in v)<=15 else 'wrong']+=1
        out[cam]=dict(c)
    return out

def run(a):
    r=load(a.recovery);s,e=r['start'],r['end']
    old={}
    for row in records(a.archive/'source-and-virtual.jsonl.gz'):
        if row['t']>e:break
        if row['t']>=s:
            p=(row['modes']['rate-aware'].get('source') or {}).get('p')
            if p:old[p['frame']]=p
    A={q['frame']:q for q in r['variants']['24']['paths']}
    B={q['frame']:q for q in r['variants']['48']['paths']}
    new={k:p for k,p in A.items() if k not in old and k in B and agrees(p,B[k])}
    ma=mono(a.monoa,{p['frame'] for p in new.values()}) if new else {}
    mb=mono(a.monob,{p['gopro_frame'] for p in new.values()}) if new else {}
    lanes={k:{} for k in ('consensus','one_mono','both_mono')}
    for k,p in new.items():
        support=[p['frame'] in ma and math.dist(p['a'],ma[p['frame']])<=2.,p['gopro_frame'] in mb and math.dist(p['b'],mb[p['gopro_frame']])<=2.]
        lanes['consensus'][k]=p
        if any(support):lanes['one_mono'][k]=p
        if all(support):lanes['both_mono'][k]=p
    # Marks are independent development checks, not training or filter inputs.
    marks=load(ROOT/'real13/anchors.json').get(str(a.id))
    result={'baseline':dict(pairs=len(old),marks=grade(old,marks) if marks else None)}
    for k,v in lanes.items():
        merged={**v,**old}
        result[k]=dict(newPairs=len(v),pairs=len(merged),marks=grade(merged,marks) if marks else None,paths=list(v.values()))
    a.out.write_text(json.dumps(dict(id=a.id,start=s,end=e,lanes=result,scoreEligible=False,limitations=['Two beam widths share evidence. Mono-selected tracks also derive from the same raw frames, not independent sensors.','No automatic score or contact certificate.']),indent=2))
    print(json.dumps({k:{n:v for n,v in q.items() if n!='paths'} for k,q in result.items()}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','recovery','monoa','monob','out'):p.add_argument(k,type=Path)
    p.add_argument('--id',type=int,required=True);run(p.parse_args())
