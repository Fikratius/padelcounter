"""Evaluate saved measured source pixels at historical development marks.
Reference is read only after reconstruction. Not independent 3D truth.
"""
import argparse,json,math
from pathlib import Path
from collections import defaultdict,Counter
from stereo import ROOT,load
from terminal_ray_recovery import records

def grade(ref,archive,threshold=15):
    frames=[defaultdict(list),defaultdict(list)]
    target=[{int(fr) for v in ref.values() for fr,*_ in v[str(i+1)]} for i in range(2)]
    for row in records(archive/'source-and-virtual.jsonl.gz'):
        p=(row['modes']['rate-aware'].get('source') or {}).get('p')
        if not p:continue
        for i,k,u in [(0,'frame','a'),(1,'gopro_frame','b')]:
            if p[k] in target[i]:frames[i][p[k]].append(p[u])
    report={};total=[Counter(),Counter()]
    for id,v in ref.items():
        row={}
        for i,cam in enumerate(('panasonic','gopro')):
            c=Counter(correct=0,wrong=0,missing=0)
            for fr,x,y in v[str(i+1)]:
                q=frames[i].get(fr,[])
                status='missing' if not q else 'correct' if min(math.dist((x,y),p) for p in q)<=threshold else 'wrong'
                c[status]+=1
            total[i].update(c);row[cam]=dict(c)
        report[id]=row
    return dict(byPoint=report,totals={cam:dict(c) for cam,c in zip(('panasonic','gopro'),total)},thresholdPx=threshold)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('archives',nargs='+',type=Path);a=p.parse_args()
    ref={**load(ROOT/'real13/anchors.json'),**load(ROOT/'real15/anchors.json')}
    report={x.name:grade(ref,x) for x in a.archives}
    a.out.write_text(json.dumps(report,indent=2))
    for k,r in report.items():print(k,r['totals'], '36',r['byPoint']['36'],'52',r['byPoint']['52'],'12',r['byPoint']['12'])
