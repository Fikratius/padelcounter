"""Offline advisory serve-departure diagnostic: measured player samples
and short ball flight segments. Source and virtual lanes remain separate.
Author interval starts enter only the evaluation. No winner used.
"""
import argparse,json,math,gzip,bisect
from pathlib import Path
from collections import Counter
import numpy as np
from players import PlayerProposals
from terminal_ray_recovery import records

def player_rows(paths,cal):
    project=PlayerProposals(cal);out={}
    for path in paths:
        for r in records(path):
            ps=[]
            for p in r['players']:
                if not p.get('box'):continue
                x,y,w,h=p['box'];q=project.position(x+w/2,y+h-2)
                if q is None:continue
                ps.append(dict(p,xy=q,side=-1 if q[1]<10 else 1))
            out[r['frame']]=dict(r,players=ps)
    return sorted(out.values(),key=lambda r:r['t'])

def flight(rows):
    if len(rows)<3:return None
    t=np.array([r['t'] for r in rows]);dt=t-t[0];x=np.array([r['xyz'] for r in rows])
    if not .039<=dt[-1]<=.18 or max(np.diff(t))>.061:return None
    if len({r['track'] for r in rows})!=1:return None
    x=x.copy();x[:,2]+=4.905*dt*dt
    X=np.c_[np.ones(len(t)),dt];c=np.linalg.lstsq(X,x,rcond=None)[0]
    err=np.linalg.norm(X@c-x,axis=1)
    if np.max(err)>.18:return None
    p,v=c
    side=-1 if p[1]<10 else 1
    if not (0<=p[0]<=10 and 0<=p[1]<=20 and .03<=p[2]<=1.35 and abs(p[1]-10)>=6.65 and 4<=np.linalg.norm(v)<=35 and -side*v[1]>=4):return None
    return dict(t=float(t[0]),end=float(t[-1]),xyz=p.tolist(),velocity=v.tolist(),side=side,fitResidual=float(max(err)),track=rows[0]['track'],readyAt=max(r['readyAt'] for r in rows))

def context(f,ps):
    t=f['t'];s=f['side'];x,y,z=f['xyz']
    if not ps or abs(ps['t']-t)>.12:return None
    pp=ps['players']
    if len(pp)!=4 or sum(p['side']==-1 for p in pp)!=2:return None
    near=sorted([(math.dist(p['xy'],[x,y]),p) for p in pp if p['side']==s],key=lambda q:q[0])
    d,p=near[0]
    if d>1.8 or near[1][0]-d<.35 or abs(p['xy'][1]-10)<6.65:return None
    receiver=[q for q in pp if q['side']==-s and (q['xy'][0]-5)*(p['xy'][0]-5)<0 and abs(q['xy'][1]-10)>=4]
    if not receiver:return None
    return dict(playerSample=ps['t'],serverXY=p['xy'],serverDistance=d,localTracklet=p.get('trackletId'),conditionalServer=p.get('persistentId'),receiverXY=[q['xy'] for q in receiver],teamCertified=False)

def scan(ball,players):
    times=[r['t'] for r in players];out=[];counts=Counter()
    for i,r in enumerate(ball):
        t=r['t'];j=bisect.bisect_left(times,t)
        if not times:break
        j=min([k for k in (j-1,j) if 0<=k<len(times)],key=lambda k:abs(times[k]-t))
        if abs(times[j]-t)>.12:continue
        counts['ballWithPlayerSample']+=1
        seg=ball[i:i+5];seg=[q for q in seg if q['t']-t<=.18]
        f=None
        for n in range(len(seg),2,-1):
            f=flight(seg[:n])
            if f:break
        if not f:continue
        counts['departureFlight']+=1
        ctx=context(f,players[j])
        if not ctx:continue
        counts['playerContext']+=1
        if out and f['t']-out[-1]['t']<.55 and f['side']==out[-1]['side']:continue
        f.update(ctx,readyAt=max(f['readyAt'],players[j]['t']),confirmed=False,legal=None,attempt=None,scoreEligible=False)
        out.append(f)
    return out,dict(counts)

def source_ball(path):
    for r in records(path):
        p=(r['modes']['rate-aware'].get('source') or {}).get('p')
        if not p or not p.get('trackIds') or p.get('sep',1)>.09:continue
        yield dict(t=r['t'],xyz=p['xyz'],track=str(p['trackIds']),readyAt=p.get('readyAt',r['t']))
def virtual_ball(path):
    for r in records(path):
        if len(r.get('selectedIds',[]))!=2:continue
        ids=sorted(r['selectedIds'])
        q=[p for p in r.get('alternatives',[]) if sorted(p.get('observationIds',[]))==ids and p['trackId']==r['trackId'] and p['sigma']<=.35]
        if len(q)!=1:continue
        yield dict(t=r['t'],xyz=q[0]['xyz'],track=str(q[0]['trackId']),readyAt=r.get('trackingReadyAt',r['readyAt']))
def grade(events,reference,players):
    ts=[r['t'] for r in players]
    def covered(t):
        j=bisect.bisect_left(ts,t)
        return any(abs(ts[k]-t)<=.11 and ((k>0 and ts[k]-ts[k-1]<=.21+1e-8) or (k+1<len(ts) and ts[k+1]-ts[k]<=.21+1e-8)) for k in (j-1,j) if 0<=k<len(ts))
    rows=[]
    for r in reference['rows']:
        t=r['start']
        if not covered(t):continue
        es=[e for e in events if abs(e['t']-t)<=1.2]
        rows.append(dict(id=r['id'],start=t,nearby=[round(e['t'],3) for e in es],matched=bool(es)))
    extra=[round(e['t'],3) for e in events if not any(abs(e['t']-r['start'])<=1.2 for r in reference['rows'])]
    return dict(authorStartWindows=len(rows),nearAuthorStart=sum(r['matched'] for r in rows),outsideKnownStartWindows=extra,rows=rows)

def run(a):
    cal=json.loads(a.calibration.read_text())[0];ps=player_rows(a.players,cal)
    report=dict(playerSamples=len(ps),lanes={},scoreEligible=False,limitations=['Source camera lane not product evidence. Virtual lane uses conditional selected model positions.','Departure is not a verified racket contact, legal serve or point.','Author interval starts are not verified serve timestamps; +/-1.2s is a diagnostic match only.','Dense player samples come from selected development windows.'])
    for name,ball in [('source',source_ball(a.source)),('virtual',virtual_ball(a.virtual))]:
        es,c=scan(list(ball),ps);g=grade(es,json.loads(a.reference.read_text()),ps)
        report['lanes'][name]=dict(counts=c,candidates=es,evaluation=g)
        print(name,json.dumps(dict(counts=c,evaluation=g,candidates=[round(e['t'],3) for e in es])),flush=True)
    a.out.write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','virtual','calibration','reference','out'):p.add_argument(k,type=Path)
    p.add_argument('players',nargs='+',type=Path);run(p.parse_args())
