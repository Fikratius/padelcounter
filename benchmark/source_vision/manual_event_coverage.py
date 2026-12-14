"""Coarse evaluation only: does any candidate of the reported type exist in
the human playback interval? Not contact correctness or score accuracy."""
import argparse,json
from pathlib import Path
from collections import Counter
def secs(x):
    h,m,s=map(int,x.split(':'));return h*3600+m*60+s
def main():
    p=argparse.ArgumentParser()
    for k in ('baseline','experiment','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    # User-reviewed broad intervals. Point 22 unresolved, no target.
    cases=[('2',['00:00:34','00:00:39'],'net_ball'),('10',['00:02:34','00:02:40'],'wall'),('12',['00:03:13','00:03:19'],'net_ball'),('20',['00:05:53','00:06:00'],'net_ball'),('36',['00:11:14','00:11:21'],'wall'),('52',['00:16:57','00:17:04'],'net_ball'),
    ('fence-10m',['00:10:15','00:10:20'],'fence'),('fence-14m',['00:14:11','00:14:16'],'fence'),('fence-28m',['00:28:51','00:28:56'],'fence'),('wall-43m',['00:43:42','00:43:47'],'wall'),('fence-54m',['00:54:09','00:54:14'],'fence'),('fence-61m',['01:01:09','01:01:14'],'fence')]
    lanes=[json.loads((x/'event-timeline.json').read_text())['events'] for x in (a.baseline,a.experiment)]
    rows=[]
    for ident,r,k in cases:
        q=dict(id=ident,range=r,reportedKind=k)
        for name,events in zip(('baseline','experiment'),lanes):
            c=Counter(e.get('contactKind') for e in events if e['kind']=='contact_candidate' and secs(r[0])<=e['t']<=secs(r[1]))
            q[name]=dict(counts=c,kindPresent=c[k]>0)
        rows.append(q)
    result=dict(rows=rows,totals={n:sum(r[n]['kindPresent'] for r in rows) for n in ('baseline','experiment')},scoreEligible=False,limitations=['Wide intervals can contain unrelated contacts; no frame-level matching.','Human review used for evaluation only.','Presence is not correctness, absence is not evidence that no contact occurred.','No winner or score inferred.'])
    a.out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
