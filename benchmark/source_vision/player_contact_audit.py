"""Position context for physical candidates; never equate proximity with hitting."""
import argparse,gzip,json,math
from pathlib import Path
from collections import Counter

def readrows(path):
    with gzip.open(path,'rt') as f:return list(map(json.loads,f))

def context(event,rows,max_age=.11):
    if not rows:return dict(status='missing_player_samples')
    t=event['t'];r=min(rows,key=lambda r:abs(r['t']-t))
    if abs(r['t']-t)>max_age:return dict(status='stale_player_sample',sampleTime=r['t'])
    ps=[dict(id=p.get('persistentId'),team=p.get('conditionalTeam'),side=p['side'],xy=p['xy'],distance=math.dist(p['xy'],event['xyz'][:2])) for p in r['players']]
    ps.sort(key=lambda p:p['distance'])
    return dict(status='position_context_only',sampleTime=r['t'],age=abs(r['t']-t),players=ps,contactConfirmed=False,lastHitter=None,teamIdentityCertified=False)

def summary(rows,start,end):
    rs=[r for r in rows if start<=r['t']<=end]
    return dict(samples=len(rs),four=sum(len(r['players'])==4 for r in rs),twoEach=sum(len(r['players'])==4 and sum(p['side']==-1 for p in r['players'])==2 for r in rs))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('audit',type=Path);p.add_argument('baseline',type=Path);p.add_argument('replay',type=Path);a=p.parse_args()
    base=readrows(a.baseline/'panasonic-players.jsonl.gz')
    ev=json.loads((a.replay/'event-timeline.json').read_text())['events']
    report=json.loads((a.audit/'report.json').read_text())
    out=[]
    for w in report['windows']:
        i=w['id'];rows=readrows(a.audit/f'players-{i}.jsonl.gz')
        t={36:677.345,52:1020.915}[i]
        out.append(dict(id=i,baseline=summary(base,w['start'],w['end']),yolo=summary(rows,w['start'],w['end']),localAssociation=w['localAssociation'],contexts=[dict(event={k:e.get(k) for k in ('id','contactKind','t','side','xyz')},context=context(e,rows)) for e in ev if abs(e['t']-t)<=.75 and e['kind']=='contact_candidate']))
    (a.audit/'contact-audit.json').write_text(json.dumps(out,indent=2))
    for w in out:
        print(json.dumps({k:v for k,v in w.items() if k!='localAssociation'}))
if __name__=='__main__':main()
