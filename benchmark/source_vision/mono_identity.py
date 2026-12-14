"""Independent identity chains over overlapping measured 2D tracklets.

Only exact candidate-index overlap and agreement of image velocity are used.
Ambiguous tracklets remain separate; no coordinates are interpolated.
"""
import numpy as np
from mono_tracks import predict

def obsmap(t):return {o['frame']:o for o in t['observations']}
def compatible(a,b):
    A,B=obsmap(a),obsmap(b);common=A.keys()&B.keys()
    if len(common)<3:return False
    if any(A[k]['index']!=B[k]['index'] for k in common):return False
    # Fit models describe the local flight only. Agreement is evaluated
    # at observed times, never by inventing a missing observation.
    tt=np.array([A[k]['t'] for k in common])
    ca,cb=np.asarray(a['coef']),np.asarray(b['coef'])
    pa=predict(ca,tt,a['center']);pb=predict(cb,tt,b['center'])
    if np.max(np.linalg.norm(pa-pb,axis=1))>5:return False
    t=float(np.mean(tt))
    va=ca[1]+(t-a['center'])*ca[2];vb=cb[1]+(t-b['center'])*cb[2]
    return np.linalg.norm(va-vb)<=max(55,.20*max(np.linalg.norm(va),np.linalg.norm(vb)))

def chain(tracklets):
    # Process high-confidence fragments first; never merge through a
    # transitive conflict. All alternatives stay available independently.
    groups=[];ambiguous=0
    for t in sorted(tracklets,key=lambda q:(-q['score'],q['start'],q['id'])):
        obs=obsmap(t);matches=[]
        for i,g in enumerate(groups):
            if t['start']>g['end'] or t['end']<g['start']:continue
            if any(obs[k]['index']!=g['observations'][k]['index'] for k in obs.keys()&g['observations'].keys()):continue
            if any(compatible(t,p) for p in g['members']):matches.append(i)
        if len(matches)==1:
            g=groups[matches[0]]
            g['observations'].update(obs);g['members'].append(t)
            g['start']=min(g['start'],t['start']);g['end']=max(g['end'],t['end'])
        else:
            ambiguous+=len(matches)>1
            groups.append(dict(observations=obs,members=[t],start=t['start'],end=t['end'],ambiguousSeed=len(matches)>1))
    result=[];mapping={}
    for i,g in enumerate(groups):
        ident=f'image-path-{i+1}'
        members=[t['id'] for t in g['members']]
        for t in members:mapping[t]=ident
        obs=[o for _,o in sorted(g['observations'].items())]
        result.append(dict(id=ident,members=members,observations=obs,start=g['start'],end=g['end'],ambiguousSeed=g['ambiguousSeed'],identityCertified=False))
    return dict(chains=result,mapping=mapping,ambiguous=ambiguous)

def audit(inp,out):
    import json,sys,math
    from stereo import ROOT,load,dump
    d=load(inp);result=[]
    for r in d:
        if r['variant']!='strict':continue
        row=dict(id=r['id'],split=r['split'])
        for name in ('monoA','monoB'):
            c=chain(r[name]);row[name]=c
        # Audit identity of joint tracks by independent chain membership.
        mA,mB=row['monoA']['mapping'],row['monoB']['mapping']
        joins=[]
        for tr in r['tracks']:
            seq=[]
            for o in tr['observations']:
                p=o['source'];k=[mA[p['monoA']],mB[p['monoB']]]
                if not seq or seq[-1]['chainPair']!=k:seq.append(dict(frame=o['frame'],t=o['t'],chainPair=k))
            joins.append(dict(trackId=tr['id'],observations=len(tr['observations']),chainPairChanges=max(0,len(seq)-1),sequence=seq))
        row['jointTracks']=joins;result.append(row)
    dump(out,result)
    refs={k:load(ROOT/f'{k}/anchors.json') for k in ('real13','real15')}
    rows=[];total={'marks':0,'chainOracle':0,'monoTracklets':0,'monoChains':0,'multiFragmentChains':0,'jointTracks':0,'jointTracksWithChanges':0}
    for r in result:
        gt=refs.get(r['split'],{}).get(str(r['id']))
        row=dict(id=r['id'],split=r['split'],jointTracks=len(r['jointTracks']),jointTracksWithChanges=sum(q['chainPairChanges']>0 for q in r['jointTracks']),cameras={})
        for cam,name in [('1','monoA'),('2','monoB')]:
            c=r[name];cs=c['chains'];idx={}
            for tr in cs:
                for p in tr['observations']:idx.setdefault(p['frame'],[]).append(p['uv'])
            stat=dict(tracklets=len(c['mapping']),chains=len(cs),multiFragmentChains=sum(len(t['members'])>1 for t in cs),ambiguous=c['ambiguous'],longestSeconds=max((t['end']-t['start'] for t in cs),default=0),longestObservations=max((len(t['observations']) for t in cs),default=0))
            if gt:
                marks=gt[cam];stat.update(marks=len(marks),chainOracle=sum(any(math.dist((x,y),p)<=15 for p in idx.get(fr,[])) for fr,x,y in marks))
                total['marks']+=stat['marks'];total['chainOracle']+=stat['chainOracle']
                for k,v in [('monoTracklets','tracklets'),('monoChains','chains'),('multiFragmentChains','multiFragmentChains')]:total[k]+=stat[v]
            row['cameras'][cam]=stat
        if gt:
            total['jointTracks']+=row['jointTracks'];total['jointTracksWithChanges']+=row['jointTracksWithChanges']
        rows.append(row)
    report=dict(total=total,rows=rows,limitations=['Independent 2D chain audit; no second camera is used in chain association.','Joint-track chain changes are possible identity breaks, not known switches to false balls.','All candidates retain measured source pixels; identity not certified.'])
    dump(str(out)+'.audit.json',report);print('MONO_IDENTITY '+json.dumps(report),flush=True)
if __name__=='__main__':
    import sys
    audit(*sys.argv[1:3])
