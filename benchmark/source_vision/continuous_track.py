"""Offline measured-candidate path graph with explicit identity breaks.

Neither labels nor scoring rules are inputs. Tracks are local hypotheses, not
certified ball identity. No synthetic observations are emitted.
"""
import math,json,sys,bisect
from collections import defaultdict
import numpy as np
from flight_fit import fit
from stereo import ROOT,load,dump

G=np.array([0.,0.,-9.81])
def norm(p):return float(np.linalg.norm(p))
def near_surface(p):
    return p[2]<=.25 or abs(p[1]-10)<=.30 and p[2]<=1.05 or min(p[0],10-p[0],p[1],20-p[1])<=.25

def solve(frames,*,tol=.30,min_support=6,ambiguity=.10,max_gap=.12,candidate_cap=8):
    fitted=fit(frames,tol=tol,min_support=min_support,margin=ambiguity,all_candidates=True,candidate_cap=candidate_cap)
    by_frame=defaultdict(list)
    for k,r in enumerate(fitted):
        by_frame[r['frame']].append(k)
    P=np.asarray([r['source']['xyz'] for r in fitted],float).reshape(-1,3)
    V=np.asarray([r['fitVelocity'] for r in fitted],float).reshape(-1,3)
    T=np.asarray([r['t'] for r in fitted])
    # Reward support and reliable geometry; penalize restart, gaps and changes
    # in flight velocity. A new track cannot inherit a prior identity.
    reward=np.asarray([.50+.70*max(0,r['score']) for r in fitted])
    active=[];proposals={}
    for f in frames:
        t=f['t'];active=[h for h in active if t-T[h[1][-1]]<=max_gap+1e-8]
        new=[]
        for i in by_frame.get(f['frame'],[]):
            paths=[(reward[i]-2.8,(i,),0)]
            for score,path,turns in active:
                j=path[-1];dt=T[i]-T[j]
                if not 0<dt<=max_gap+1e-8 or T[i]-T[path[0]]>3.0:continue
                dx=P[i]-P[j]
                if norm(dx)>42*dt+.10:continue
                # Both local fits must explain the same displacement.
                forward=norm(dx-V[j]*dt-.5*G*dt*dt)
                backward=norm(dx-V[i]*dt+.5*G*dt*dt)
                dv=norm(V[i]-V[j]-G*dt)
                limit=.16+.85*dt
                turn=False
                if max(forward,backward)>limit or dv>9:
                    # Only allow a discontinuity near a real surface, with
                    # an observed close spatial link. Not a contact verdict.
                    if dt>.065 or not (near_surface(P[j]) or near_surface(P[i])) or min(forward,backward)>.28 or norm(dx)>.65:
                        continue
                    turn=True
                # Longer history constrains handoffs even when local fits overlap.
                if len(path)>=3 and not turn:
                    h=next((k for k in reversed(path[:-1]) if .075<=T[j]-T[k]<=.20),None)
                    if h is not None:
                        d=T[j]-T[h];vv=(P[j]-P[h])/d+.5*G*d
                        if norm(dx-vv*dt-.5*G*dt*dt)>.22+1.6*dt:continue
                penalty=.65*(forward+backward)/(2*limit)+.10*min(3,dv/5)+2.4*max(0,dt-.025)
                if turn:penalty+=.65
                paths.append((score+reward[i]-penalty,path+(i,),turns+int(turn)))
            paths.sort(key=lambda h:-h[0])
            keep=[]
            for h in paths:
                if any(h[1][-4:]==g[1][-4:] for g in keep):continue
                keep.append(h)
                if len(keep)==3:break
            new.extend(keep)
            for score,path,turns in keep:
                if len(path)<5 or T[path[-1]]-T[path[0]]<.095 or score<=0:continue
                key=(path[0],path[-1])
                old=proposals.get(key)
                if old is None or score>old[0]:proposals[key]=(score,path,turns)
        active.extend(new)
        # Bound hypotheses per last observation and time window.
        active.sort(key=lambda h:-h[0]);active=active[:192]
    # Globally select non-overlapping positive-score measured paths. Gaps
    # between paths are explicit identity resets, not joins.
    ordered=sorted(proposals.values(),key=lambda h:T[h[1][-1]])
    ends=[T[h[1][-1]] for h in ordered]
    best=[0.];parent=[]
    for i,(score,path,_) in enumerate(ordered):
        k=bisect.bisect_left(ends,T[path[0]]-1e-8,0,i)
        take=score+best[k]
        if take>best[-1]+1e-9:best.append(take);parent.append((True,k))
        else:best.append(best[-1]);parent.append((False,i))
    chosen=[];i=len(ordered)
    while i:
        yes,k=parent[i-1]
        if yes:chosen.append(ordered[i-1])
        i=k
    chosen.reverse()
    # Check competing paths that overlap most of the chosen time interval.
    # Suppress the ambiguous path rather than stitching divergent alternatives.
    result=[];suppressed=0
    for score,path,turns in chosen:
        pmap={fitted[j]['frame']:j for j in path};amb=False
        for alt_score,alt,_ in ordered:
            if alt==path or alt_score<score*.88:continue
            if T[alt[0]]>T[path[0]]+.08 or T[alt[-1]]<T[path[-1]]-.08:continue
            common=[(pmap[fitted[j]['frame']],j) for j in alt if fitted[j]['frame'] in pmap]
            if len(common)<max(4,.6*len(path)):continue
            distinct=sum(norm(P[a]-P[b])>.25 for a,b in common)
            if distinct>=.45*len(common):amb=True;break
        if amb:suppressed+=1;continue
        tid=f"tracklet-{len(result)+1}"
        rows=[{**fitted[j],'trackId':tid,'identityCertified':False} for j in path]
        result.append(dict(id=tid,score=float(score),turnHints=turns,start=rows[0]['t'],end=rows[-1]['t'],observations=rows,identityCertified=False))
    return {'tracklets':result,'fittedCandidates':len(fitted),'suppressedAmbiguous':suppressed,'identityCertified':False}

def fit_arc(rows,t0):
    t=np.asarray([q['t']-t0 for q in rows])
    p=np.asarray([q['source']['xyz'] for q in rows])
    if len(t)<4 or t[-1]-t[0]<.055 or any(b-a>.065 for a,b in zip(t,t[1:])):return None
    if any(q['source'].get('sep',1)>.09 or abs(q['source'].get('clockResidual',1))>.012 or q['source'].get('angle',0)<.03 for q in rows):return None
    for a,b in zip(rows,rows[1:]):
        if b['source']['frame']<=a['source']['frame'] or b['source']['gopro_frame']<=a['source']['gopro_frame']:return None
    X=np.c_[np.ones(len(t)),t]
    z=p-.5*t[:,None]**2*G
    coef=np.linalg.lstsq(X,z,rcond=None)[0];err=norm((X@coef-z).ravel())/math.sqrt(len(t))
    if err>.12:return None
    return coef,err

def surface_contacts(tracklets,boundary_only=None):
    """Two independent measured arcs within ONE tracklet. No FIP certification."""
    out=[]
    for tr in tracklets:
        rows=tr['observations']
        if any(q.get('trackId')!=tr['id'] for q in rows):continue
        for k in range(4,len(rows)-3):
            if boundary_only is not None and k!=boundary_only:continue
            pre=rows[max(0,k-6):k];post=rows[k:k+6]
            a,b=pre[-1]['t'],post[0]['t']
            if not 0<b-a<=.10:continue
            if pre[-1]['source']['gopro_frame']>=post[0]['source']['gopro_frame']:continue
            mid=(a+b)/2;u=fit_arc(pre,mid);v=fit_arc(post,mid)
            if u is None or v is None:continue
            A,ea=u;B,eb=v
            d=A[0]-B[0];dv=A[1]-B[1]
            den=float(dv@dv)
            if den<9:continue
            tau=float(np.clip(-(d@dv)/den,a-mid,b-mid))
            pa=A[0]+A[1]*tau+.5*G*tau*tau;pb=B[0]+B[1]*tau+.5*G*tau*tau
            gap=norm(pa-pb)
            if gap>.18:continue
            p=(pa+pb)/2;va=A[1]+G*tau;vb=B[1]+G*tau
            if max(norm(va),norm(vb))>42:continue
            x,y,z=p;kind=None
            if not (-.08<=x<=10.08 and -.08<=y<=20.08):continue
            if -.05<=z<=.15 and va[2]<-1.5 and vb[2]>.5:kind='floor'
            elif abs(y-10)<=.18 and .15<=z<=.95 and abs(va[1])>=3 and (va[1]*vb[1]<0 or abs(vb[1])<=.28*abs(va[1])):kind='net'
            elif z>=.15 and ((min(x,10-x)<=.15 and va[0]*vb[0]<0 and abs(va[0])>=2) or (min(y,20-y)<=.15 and va[1]*vb[1]<0 and abs(va[1])>=2)):kind='wall_or_fence'
            if not kind:continue
            t=mid+tau
            if any(e['kind']==kind and e['trackId']==tr['id'] and abs(e['t']-t)<.12 for e in out):continue
            out.append(dict(kind=kind,t=t,xyz=p.tolist(),trackId=tr['id'],arcGap=gap,preResidual=ea,postResidual=eb,preSpeed=norm(va),postSpeed=norm(vb),preFrames=[q['frame'] for q in pre],postFrames=[q['frame'] for q in post],geometrySupported=True,confirmed=False))
    return out

def audit(inp,out):
    d=load(inp);pred=[]
    for s in d['segments']:
        if s.get('variant')!='baseline' or s.get('clock')!='prior_clock' and s['id']!='pilot45':continue
        for variant,cfg in [('strict',dict(tol=.18,min_support=5)),('robust',dict(tol=.30,min_support=6))]:
            r=solve(s['frames'],**cfg);r.update(id=s['id'],split=s['split'],variant=variant,frames=len(s['frames']))
            r['contacts']=surface_contacts(r['tracklets']);pred.append(r)
    dump(out,pred)
    anchors={k:load(ROOT/f'{k}/anchors.json') for k in ('real13','real15')}
    total={};rows=[]
    for r in pred:
        q={k:v for k,v in r.items() if k!='tracklets'}
        obs=[o for tr in r['tracklets'] for o in tr['observations']]
        q.update(published=len(obs),tracks=len(r['tracklets']),longestTrack=max((len(t['observations']) for t in r['tracklets']),default=0),longestSeconds=max((t['end']-t['start'] for t in r['tracklets']),default=0),contactsCount=len(r['contacts']))
        ref=anchors.get(r['split'],{}).get(str(r['id']))
        if ref:
            idx={1:{},2:{}}
            for o in obs:
                c=o['source']
                for cam,f,uv in ((1,c['frame'],c['a']),(2,c['gopro_frame'],c['b'])):idx[cam].setdefault(f,[]).append((uv,o['trackId']))
            q.update(marks=0,correct=0,wrong=0,missing=0)
            for cam,ms in ref.items():
                for f,x,y in ms:
                    q['marks']+=1;p=idx[int(cam)].get(f,[])
                    if any(math.dist((x,y),z)<=15 for z,_ in p):q['correct']+=1
                    elif p:q['wrong']+=1
                    else:q['missing']+=1
            g=total.setdefault(r['variant'],dict(marks=0,correct=0,wrong=0,missing=0,published=0,tracks=0,contactsCount=0,suppressedAmbiguous=0))
            for k in g:g[k]+=q[k]
        else:
            q['nearNetControl']=[dict(t=o['t'],xyz=o['source']['xyz'],trackId=o['trackId']) for o in obs if abs(o['t']-36.9)<=.5 and abs(o['source']['xyz'][1]-10)<1]
        rows.append(q)
    report=dict(total=total,rows=rows,limitations=['Offline tracklets, max 3 s each; identity is not certified between tracklets.','No invented coordinates or forced bridges.','Physical contacts require two fitted measured arcs, but clock and identity not certified.','Development anchor accuracy is not full match scoring.'])
    dump(str(out)+'.audit.json',report);print('CONTINUOUS_TRACK '+json.dumps(report),flush=True)

if __name__=='__main__':audit(*sys.argv[1:3])
