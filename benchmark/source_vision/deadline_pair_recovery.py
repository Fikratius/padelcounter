"""Re-estimate delayed source hypotheses from raw pixel banks within 350ms.
The delayed output's XYZ/pixels/winner are NEVER inputs to recovery.
The late metadata only nominates targets for an offline diagnostic.
"""
import argparse,bisect,gzip,json,math,time
from pathlib import Path
from collections import Counter
import numpy as np
from stereo import ROOT,load,pair
from terminal_ray_recovery import records
from joint_neural_stereo import bank,cue
from joint_neural_lag_ab import inverse
from direct_pair_beam import beam
from causal_pixel_recovery import fit,pick
from async_rays import triangulate

def main(a):
    started=time.monotonic();manifest=load(a.archive/'source-manifest.json');clock=manifest['clock']
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in load(a.calibration)]
    late={};on={}
    for r in records(a.archive/'source-and-virtual.jsonl.gz'):
        p=(r['modes']['rate-aware'].get('source') or {}).get('p')
        if not p:continue
        if p.get('readyAt',r['t'])>r['t']+.35+1e-8:late[r['frame']]=p
        else:on[r['frame']]=p
    # Short contiguous groups nominated only from lateness metadata.
    frames=sorted(late);clusters=[]
    for fr in frames:
        if not clusters or fr-clusters[-1][-1]>20:clusters.append([fr])
        else:clusters[-1].append(fr)
    wanted=set()
    for c in clusters:wanted.update(range(max(0,c[0]-15),c[-1]+16))
    lo,hi=min(wanted),max(wanted);A={};B=[];bt=[]
    for r in records(a.rawa):
        if r['frame']>hi:break
        if r['frame'] in wanted:A[r['frame']]=r
    for r in records(a.rawb):
        t=inverse(r['t'],clock)
        if t>hi/50+.03:break
        if any(f in wanted for f in (round(t*50)-1,round(t*50),round(t*50)+1)):
            B.append(r);bt.append(t)
    print('late',len(late),'clusters',len(clusters),'rawA',len(A),'rawB',len(B),flush=True)
    rows={};rawPairs={};counts=Counter()
    for fr,raw in A.items():
        t=fr/50;j=bisect.bisect_left(bt,t);js=[k for k in (j-1,j) if 0<=k<len(B)]
        if not js:continue
        k=min(js,key=lambda k:abs(bt[k]-t));rawb=B[k];dt=bt[k]-t
        if abs(dt)>.010:continue
        ra,rb=bank(raw),bank(rawb)
        x,y=ra['candidates'],rb['candidates']
        ia={tuple(p[:2]):i for i,p in enumerate(x)};ib={tuple(p[:2]):i for i,p in enumerate(y)}
        ps=pair(x,y,cal,fr,rawb['frame'],dt);ready=max(raw['readyAt'],inverse(rawb['readyAt'],clock))
        for p in ps:
            i,j=ia[tuple(p['a'])],ib[tuple(p['b'])]
            p.update(rawIndices=[ra['rawIndices'][i],rb['rawIndices'][j]],neuralCue=(cue(ra['scores'][i])+cue(rb['scores'][j]))/2,readyAt=ready)
        # Keep geometric reserves, not just highest neural score.
        ranked=sorted(ps,key=lambda p:-(p['neuralCue']-6*p['sep']))
        keep=ranked[:24]
        for p in ps:
            if len(keep)>=28:break
            if p not in keep:keep.append(p)
        rows[fr]=keep;rawPairs[fr]=(raw,rawb,dt,ready)
    patches={};clustersOut=[]
    for c in clusters:
        cnt=Counter();new={}
        # 160ms core with 140ms context; all observations used for a target
        # are available by the first core timestamp + 350ms.
        for lo in range(c[0],c[-1]+1,8):
            hi=lo+8;limit=lo/50+.35
            rr=[];available=[]
            for fr in range(max(0,lo-7),hi+7):
                if fr not in rows or rawPairs[fr][3]>limit:continue
                ps=rows[fr];available.append(rawPairs[fr][3])
                # On-time old pairs are not forced as anchors: even those
                # may be wrong. Both beams see the same measured bank.
                rr.append((fr/50,ps))
            if len(rr)<8:continue
            sel,paths=beam(rr,width=24);alt,_=beam(rr,width=48)
            ready=max(available,default=lo/50)
            for path in paths:
                if len(path)<6:continue
                for p in path:
                    fr=p['frame']
                    if fr not in late or not lo<=fr<hi:continue
                    cnt['beamTarget']+=1
                    other=alt.get(fr)
                    if not other or other['rawIndices']!=p['rawIndices']:continue
                    cnt['agreed']+=1
                    # Held-out target. Each fit uses distinct subsets of
                    # the remaining actual source pixels, then reselects
                    # the target from its entire raw bank.
                    anchors=[q for q in path if q['frame']!=fr and abs(q['frame']-fr)<=10]
                    if len(anchors)<5 or min(abs(q['frame']-fr) for q in anchors)>3 or anchors[-1]['frame']-anchors[0]['frame']<5:continue
                    fs=[fit(anchors,cal,fr/50,phase) for phase in (0,1)]
                    if any(f is None for f in fs):continue
                    q0,q1=[f[0] for f in fs]
                    if np.linalg.norm(q0[:3]-q1[:3])>.12 or np.linalg.norm(q0[3:]-q1[3:])>3:continue
                    cnt['stableArc']+=1
                    ra,rb,dt,rawReady=rawPairs[fr]
                    picks=[(pick(ra,cal[0],0,q),pick(rb,cal[1],dt,q)) for q in (q0,q1)]
                    if any(x is None for pp in picks for x in pp):continue
                    if [x[0] for x in picks[0]]!=[x[0] for x in picks[1]] or [x[0] for x in picks[0]]!=p['rawIndices']:continue
                    ia,ib=p['rawIndices'];aa,bb=ra['ball'][ia][:2],rb['ball'][ib][:2]
                    fits=[triangulate(aa,bb,cal,0,dt,q,0) for q in (q0,q1)]
                    if any(q is None or q['sep']>.08 or q['rayCondition']>45 or np.linalg.norm(np.array(q['xyz'])-f[:3])>.16 for q,f in zip(fits,(q0,q1))):continue
                    if math.dist(fits[0]['xyz'],fits[1]['xyz'])>.08:continue
                    z=fits[0];t=fr/50
                    if ready>t+.35+1e-8 or not (0<=z['xyz'][0]<=10 and 0<=z['xyz'][1]<=20 and -.025<=z['xyz'][2]<=7):continue
                    z.update(frame=fr,gopro_frame=rb['frame'],a=aa,b=bb,rawIndices=[ia,ib],readyAt=max(t,ready),source='model_assisted_two_source_rays',identityCertified=False,calibrationCertified=False,scoreEligible=False,recovery='bounded_deadline_raw_pair',anchorFrames=[q['frame'] for q in anchors],fitRms=[f[1] for f in fs])
                    new[fr]=z;cnt['recovered']+=1
        counts.update(cnt);patches.update(new)
        # Late output only enters this diagnostic after all selections.
        comparison=[math.dist(p['xyz'],late[fr]['xyz']) for fr,p in new.items()]
        clustersOut.append({'start':c[0]/50,'end':c[-1]/50,'lateFrames':len(c),'counts':dict(cnt),'oldAgreement25cm':sum(d<=.25 for d in comparison),'paths':list(new.values())})
        print(c[0]/50,c[-1]/50,len(c),dict(cnt),flush=True)
    ref=load(a.reference)['rows'];focus=[]
    for q in ref:
        if not q['outcome']:continue
        t=q['outcome']['terminalTime'];old=[fr for fr in late if abs(fr/50-t)<=.75];new=[fr for fr in patches if abs(fr/50-t)<=.75]
        focus.append({'id':q['id'],'late':len(old),'recovered':len(new),'agreement25cm':sum(math.dist(patches[fr]['xyz'],late[fr]['xyz'])<=.25 for fr in new)})
    # Preserve the old archive separately. New accepted replacement has
    # its actual bounded readyAt; all unresolved late points remain late.
    n=0
    with gzip.open(a.out/'source-and-virtual.jsonl.gz','wt',compresslevel=3) as f:
        for r in records(a.archive/'source-and-virtual.jsonl.gz'):
            assert n==r['frame'];n+=1
            if r['frame'] in patches:r['modes']['rate-aware']['source']={'p':patches[r['frame']]}
            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    assert n==manifest['frames']
    manifest.update(deadlinePairRecoveryDiagnostic=True,sourceCoverageCertified=False)
    (a.out/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
    report={'frames':n,'late':len(late),'recovered':len(patches),'counts':dict(counts),'focus':focus,'clusters':clustersOut,'seconds':time.monotonic()-started,'limitations':['Retrospective target nomination from late metadata only, not actual online scheduling.','Raw bank selection uses no late XYZ/pixels or winner; two dependent beam widths and held-out target fit.','Availability bound is based on stored clocks, not measured compute latency; no identity or camera calibration certificate.','Old position agreement is not truth. No new GoPro decode.']}
    a.report.write_text(json.dumps(report,indent=2))
    print('done',len(patches),dict(counts),focus,report['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','calibration','rawa','rawb','reference','out','report'):p.add_argument(k,type=Path)
    main(p.parse_args())
