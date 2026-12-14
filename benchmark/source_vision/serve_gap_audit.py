"""Find advisory serve brackets across missing racket-contact observations.
No interpolated ball positions emitted as observations, no legal serve inferred.
Reference timestamps are consulted only for grading."""
import argparse,bisect,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from serve_departure_audit import player_rows,source_ball,virtual_ball,context,grade

def post_fit(rows):
    if len(rows)<3:return None
    t=np.array([r['t'] for r in rows]);dt=t-t[0];x=np.array([r['xyz'] for r in rows])
    if not .059<=dt[-1]<=.22 or max(np.diff(t))>.101 or len({r['track'] for r in rows})!=1:return None
    x=x.copy();x[:,2]+=4.905*dt*dt
    X=np.c_[np.ones(len(t)),dt];c=np.linalg.lstsq(X,x,rcond=None)[0];p,v=c
    if np.max(np.linalg.norm(X@c-x,axis=1))>.25 or not 6<=np.linalg.norm(v)<=35:return None
    return p,v

def bracket(pre,post,ps):
    if len(pre)<3:return None
    a,b=pre[-1],post[0];gap=b['t']-a['t']
    if not .07<=gap<=.45:return None
    if a['t']-pre[0]['t']>.18 or any(r['track']!=a['track'] for r in pre):return None
    if max(math.dist(r['xyz'],a['xyz']) for r in pre)>.55:return None
    f=dict(t=a['t'],xyz=a['xyz'],side=-1 if a['xyz'][1]<10 else 1)
    if abs(a['xyz'][1]-10)<6.65 or not .03<=a['xyz'][2]<=1.35:return None
    ctx=context(f,ps)
    if not ctx:return None
    q=post_fit(post)
    if q is None:return None
    p,v=q;s=f['side'];delta=np.asarray(p)-a['xyz']
    if -s*delta[1]<1.8 or -s*v[1]<6 or s*(p[1]-10)<-.1:return None
    # Backward flight must pass near last observed preparation position,
    # within the gap. This is a feasibility constraint, not a measured hit.
    d=(a['xyz'][1]-p[1])/v[1]
    if not -gap-.06<=d<=-.02:return None
    q=p+d*v+np.array([0,0,-4.905*d*d])
    if np.linalg.norm(q-np.array(a['xyz']))>.9:return None
    return dict(t=float(a['t']),end=float(b['t']),interval=[a['t'],b['t']],fitDepartureTime=float(b['t']+d),side=s,xyz=a['xyz'],velocity=v.tolist(),postXYZ=p.tolist(),readyAt=max([r['readyAt'] for r in pre+post]+[ps['t']]),**ctx,confirmed=False,legal=None,attempt=None,scoreEligible=False)

def scan(ball,players):
    times=[r['t'] for r in players];out=[];counts=Counter()
    for i in range(3,len(ball)-2):
        a,b=ball[i-1:i+1]
        if not .07<=b['t']-a['t']<=.45:continue
        j=bisect.bisect_left(times,a['t'])
        if not times:break
        j=min([k for k in (j-1,j) if 0<=k<len(times)],key=lambda k:abs(times[k]-a['t']))
        if abs(times[j]-a['t'])>.12:continue
        counts['candidateGaps']+=1
        pre=ball[i-3:i]
        post=ball[i:i+5];post=[r for r in post if r['t']-b['t']<=.22]
        for n in range(len(post),2,-1):
            q=bracket(pre,post[:n],players[j])
            if q:
                if not out or q['t']-out[-1]['t']>.55:out.append(q)
                break
    return out,dict(counts)
def main():
    p=argparse.ArgumentParser()
    for k in ('source','virtual','direct','calibration','reference','out'):p.add_argument(k,type=Path)
    p.add_argument('players',nargs='+',type=Path);a=p.parse_args()
    ps=player_rows(a.players,json.loads(a.calibration.read_text())[0]);ref=json.loads(a.reference.read_text())
    out={}
    for name,b in [('source',source_ball(a.source)),('virtual',virtual_ball(a.virtual)),('direct',json.loads(a.direct.read_text()))]:
        es,c=scan(list(b),ps);g=grade(es,ref,ps);out[name]=dict(candidates=es,counts=c,evaluation=g)
        print(name,json.dumps(dict(counts=c,evaluation=g,candidates=[e['interval'] for e in es])),flush=True)
    a.out.write_text(json.dumps(dict(lanes=out,scoreEligible=False,limitations=['Offline conditional brackets, not racket observations.','Source and virtual projections are correlated.','No known outcome used in inference.']),indent=2))
if __name__=='__main__':main()
