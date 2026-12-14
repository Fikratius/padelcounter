"""Count side-specific observations and MHT selections in identical archive replays."""
import argparse,gzip,json
from collections import Counter
from pathlib import Path
def records(file):
    with gzip.open(file,'rt') as f:
        yield from map(json.loads,f)
def run(source,replays,out):
    summaries={}
    for path in replays:
        r=json.loads((path/'report.json').read_text())
        counts={str(s):Counter() for s in (-1,1)}
        for a,b in zip(records(source/'source-and-virtual.jsonl.gz'),records(path/'match-history-frames.jsonl.gz'),strict=True):
            assert a['frame']==b['frame']
            p=(a['modes']['rate-aware'].get('source') or {}).get('p')
            if not p:continue
            y=p['xyz'][1]-10
            if y==0:continue
            s='1' if y>0 else '-1';c=counts[s]
            c['source']+=1;c['any']+=bool(b['cameras']);c['twoRays']+=len(b['cameras'])==2;c['selected']+=bool(b['selectedIds'])
            if abs(y)<1:
                c['nearSource']+=1;c['nearAny']+=bool(b['cameras']);c['nearTwoRays']+=len(b['cameras'])==2
        summaries[path.name]=dict(mount=r.get('mount'),counts=counts,scoreEligible=False)
    out.write_text(json.dumps(summaries,indent=2))
    print(json.dumps(summaries))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('out',type=Path);p.add_argument('replays',type=Path,nargs='+')
    a=p.parse_args();run(a.source,a.replays,a.out)
