"""Replace measured player samples for diagnostic windows; never import local IDs."""
import argparse,gzip,json
from pathlib import Path

def readrows(path):
    with gzip.open(path,'rt') as f:return list(map(json.loads,f))

def patch(base,windows):
    ranges=[]
    for start,end,rows in windows:
        if start>end or any(start<=b and end>=a for a,b in ranges):raise ValueError('invalid replacement range')
        ranges.append((start,end))
        if not rows or any(not start<=r['t']<=end for r in rows):raise ValueError('replacement outside declared window')
        if any(a['t']>=b['t'] for a,b in zip(rows,rows[1:])):raise ValueError('nonmonotonic replacement')
        base=[r for r in base if not start<=r['t']<=end]
        for r in rows:
            ps=[{k:v for k,v in p.items() if k not in ('persistentId','conditionalTeam','trackletId','trackletStatus','identityCertified')} for p in r['players']]
            base.append(dict(frame=r['frame'],t=r['t'],players=ps))
    base.sort(key=lambda r:r['t'])
    if any(a['t']>=b['t'] for a,b in zip(base,base[1:])):raise ValueError('nonmonotonic player clock')
    return base

def main():
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path);p.add_argument('audit',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    ws=json.loads((a.audit/'report.json').read_text())['windows']
    out=patch(readrows(a.base),[(w['start'],w['end'],readrows(a.audit/f"players-{w['id']}.jsonl.gz")) for w in ws])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(a.output,'wt') as f:
        for r in out:f.write(json.dumps(r,allow_nan=False)+'\n')
    print('PATCHED',len(out))
if __name__=='__main__':main()
