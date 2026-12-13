"""Bounded candidate reconstruction from raw Panasonic/GoPro image coordinates.
No reference labels in candidate generation. Unknown clock is explicitly uncertified.
"""
import argparse,json,math,bisect
from pathlib import Path
import numpy as np
import cv2 as cv
ROOT=Path(__file__).resolve().parents[2]/'research/padelvic-pilot'
def load(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,separators=(',',':')))
def rays(cam,ps):
    if not len(ps):return np.empty((0,3))
    uv=np.asarray(ps,dtype=float)[:,:2].reshape(-1,1,2)
    xy=cv.undistortPoints(uv,cam['K'],cam['D'])[:,0,:]
    u=np.c_[xy,np.ones(len(xy))]@cam['R']
    return u/np.linalg.norm(u,axis=1)[:,None]

def pair(a,b,cal,fa,fb,dt):
    u,v=rays(cal[0],a),rays(cal[1],b)
    if not len(u) or not len(v):return []
    A,B=[q['C'] for q in cal];w=A-B
    u,v=u[:,None,:],v[None,:,:]
    d=np.sum(u*v,axis=-1);den=np.maximum(1-d*d,1e-8)
    da=np.sum(u*w,axis=-1);db=np.sum(v*w,axis=-1)
    s=(db*d-da)/den;t=(db-da*d)/den
    p=A+s[...,None]*u;q=B+t[...,None]*v
    X=(p+q)*.5;e=np.linalg.norm(p-q,axis=-1)
    ok=(X[...,0]>-.2)&(X[...,0]<10.2)&(X[...,1]>-.18)&(X[...,1]<20.2)&(X[...,2]>=-.05)&(X[...,2]<7)&(s>7)&(t>7)&(e<.135)&(den>.001)
    rows=[]
    for i,j in np.argwhere(ok):
        rows.append(dict(xyz=X[i,j].tolist(),sep=float(e[i,j]),a=a[i][:2],b=b[j][:2],frame=fa,gopro_frame=fb,clockResidual=dt,angle=float(np.arcsin(np.sqrt(min(1,den[i,j])))),source='two_source_rays'))
    return sorted(rows,key=lambda x:x['sep'])

def rank(rows,times,fps,cap=8):
    # Score the candidate, not an already committed track. Flight support
    # across short holes; at contacts geometric-only proposals still survive.
    # Bound pre-ranking to 48 per timestamp to avoid combinatorial growth.
    pools=[r[:48] for r in rows]
    xyz=[np.asarray([q['xyz'] for q in row],float).reshape(-1,3) for row in pools]
    result=[]
    for i,row in enumerate(pools):
        C=xyz[i];support=np.zeros(len(C))
        if not len(C):result.append([]);continue
        for g in (1,2,3):
            if i<g or i+g>=len(xyz):continue
            P,Q=xyz[i-g],xyz[i+g]
            if not len(P) or not len(Q):continue
            d1=times[i]-times[i-g];d2=times[i+g]-times[i]
            if not (0<d1<=.13 and 0<d2<=.13):continue
            velocity=(C[None,:,:]-P[:,None,:])/d1
            speed=np.linalg.norm(velocity,axis=2)
            pi,ci=np.where((speed>=.8)&(speed<=45))
            if not len(pi):continue
            guess=C[ci]+velocity[pi,ci]*d2
            guess[:,2]-=4.905*d2*(d1+d2)
            error=np.min(np.linalg.norm(guess[:,None,:]-Q[None,:,:],axis=2),axis=1)
            values=np.maximum(0,1-error/(.14+1.8*max(d1,d2)))
            hits=np.zeros(len(C));np.maximum.at(hits,ci,values)
            support+=hits
        # Reserve two slots for pure geometry: a collision need not be ballistic.
        # Rank the remaining hypotheses by support, retaining pixel provenance.
        q=[{**p,'score':float(.52+.28*min(1,support[j]/2)+.18*(1-p['sep']/.135)),'smooth':2,'motionSupport':float(support[j])} for j,p in enumerate(row)]
        ranked=sorted(q,key=lambda p:(-p['score'],p['sep']))
        keep=ranked[:max(0,cap-2)]
        for p in q:
            if len(keep)>=cap:break
            if p not in keep:keep.append(p)
        result.append(keep)
    return result

def reconstruct(a,b,ta,tb,cal,offset,fps,ids_a=None,ids_b=None):
    if not a or not b:raise ValueError('empty candidate clock')
    if len(a)!=len(ta) or len(b)!=len(tb) or not all(y>x for x,y in zip(ta,ta[1:])) or not all(y>x for x,y in zip(tb,tb[1:])):raise ValueError('bad source clock')
    ids_a=list(range(len(a))) if ids_a is None else ids_a
    ids_b=list(range(len(b))) if ids_b is None else ids_b
    step=float(np.median(np.diff(tb))) if len(tb)>1 else 1/fps
    raw=[]
    for i,t in enumerate(ta):
        target=t+(offset(t) if callable(offset) else offset);j=bisect.bisect_left(tb,target)
        neighbors=[k for k in (j-1,j) if 0<=k<len(tb)]
        if not neighbors:raw.append([]);continue
        k=min(neighbors,key=lambda k:abs(tb[k]-target));dt=tb[k]-target
        if abs(dt)>step*.55:raw.append([]);continue
        raw.append(pair(a[i],b[k],cal,ids_a[i],ids_b[k],dt))
    ranked=rank(raw,ta,fps)
    frames=[dict(t=t,frame=ids_a[i],candidates=ranked[i]) for i,t in enumerate(ta)]
    return frames,raw

def archive(out):
    cal=[{k:np.asarray(v) for k,v in x.items()} for x in load(ROOT/'calibration.json')]
    docs=[];raw_docs={}
    for rid in (10,12,17,20):
        data=[{int(k):v for k,v in load(ROOT/f'real13/cand-{rid}-{c}.json').items()} for c in (1,2)]
        ids=[list(range(min(x),max(x)+1)) for x in data]
        a,b=[[x.get(k,[]) for k in ks] for x,ks in zip(data,ids)]
        ta=[k/50 for k in ids[0]];tb=[k/(60000/1001) for k in ids[1]]
        off=load(ROOT/f'real13/stereo-{rid}.json')['offset']
        frames,raw=reconstruct(a,b,ta,tb,cal,off,50,*ids)
        docs.append(dict(id=rid,frames=frames,sourceDelay=.08,offset=off))
        raw_docs[rid]=(raw,frames)
    dump(out,{'source':'archived_native_pixel_candidates','segments':docs,'clockCertified':False,'coverageCertified':False})
    # Read labels only after persisting candidate predictions.
    anchors=load(ROOT/'real13/anchors.json');report=[]
    for rid,(raw,frames) in raw_docs.items():
        modes={'all_geometry':raw,'geometry8':[r[:8] for r in raw],'motion8':[f['candidates'] for f in frames]}
        old=load(ROOT/f'real13/stereo-{rid}.json')['obs'];modes['old_stereo']=list(old.values())
        row={'clip':rid,'frames':len(frames),'marks':sum(map(len,anchors[str(rid)].values()))}
        for mode,rs in modes.items():
            idx={1:{},2:{}}
            for cs in rs:
                for p in cs:
                    for cam,f,uv in [(1,'frame','a'),(2,'gopro_frame','b')]:
                        idx[cam].setdefault(p[f],[]).append(p[uv])
            row[mode]=sum(any(math.dist((x,y),p)<=15 for p in idx[int(cam)].get(f,[])) for cam,ms in anchors[str(rid)].items() for f,x,y in ms)
        report.append(row)
    summary={'rows':report,'total':{k:sum(r[k] for r in report) for k in ('marks','all_geometry','geometry8','motion8','old_stereo')},'limitations':['Candidate availability at 15px, not selected track accuracy.','Four previously reviewed clips; per-clip clock offsets from prior development, not new calibration.','No score labels used in reconstruction.']}
    dump(str(out)+'.audit.json',summary);print('SOURCE_STEREO '+json.dumps(summary),flush=True)

def bounded_reconstruct(a,b,ta,tb,cal,offset,fps,chunk=500):
    # Three observations on either side are sufficient for the ranker.
    # Preserve absolute frame numbers and discard overlap from output.
    frames=[];pairs=0
    for start in range(0,len(a),chunk):
        end=min(start+chunk,len(a));left=max(0,start-3);right=min(len(a),end+3)
        f,raw=reconstruct(a[left:right],b,ta[left:right],tb,cal,offset,fps,list(range(left,right)))
        frames.extend(f[start-left:end-left]);pairs+=sum(map(len,raw[start-left:end-left]))
    return frames,pairs

def full_archive(out):
    cal=[{k:np.asarray(v) for k,v in x.items()} for x in load(ROOT/'calibration.json')]
    a,b=[load(ROOT/f'real10/full/fast{c}-54.json') for c in (1,2)]
    ta=[i/25 for i in range(len(a['ball']))];tb=[i/25 for i in range(len(b['ball']))]
    f,pairs=bounded_reconstruct(a['ball'],b['ball'],ta,tb,cal,0,25)
    data={'source':'historical_25hz_candidate_arrays','segments':[{'id':'historical','frames':f,'sourceDelay':.16,'offset':0}],'clockCertified':False,'coverageCertified':False}
    dump(out,data)
    result={'timeline_samples':len(f),'timeline_seconds':ta[-1] if ta else 0,'panasonic_nonempty':sum(bool(x) for x in a['ball']),'gopro_nonempty':sum(bool(x) for x in b['ball']),'paired_frames':sum(bool(x['candidates']) for x in f),'pairs':pairs,'panasonic_completed_windows':a.get('completed',[]),'gopro_completed_windows':b.get('completed',[]),'limitations':['Stored arrays contain unprocessed/empty placeholders, not a continuous decoded video.','No automatic score truth or validated clock.']}
    dump(str(out)+'.audit.json',result);print('SOURCE_FULL_ARCHIVE '+json.dumps(result),flush=True)

def video(inp,out,offset):
    cal=[{k:np.asarray(v) for k,v in x.items()} for x in load(ROOT/'calibration.json')]
    d=load(inp);a,b=d['panasonic'],d['gopro']
    f,pairs=bounded_reconstruct(a['ball'],b['ball'],a['timestamps'],b['timestamps'],cal,offset,a['fps'])
    data={'source':'original_video_classical_candidates','segments':[{'id':'continuous','frames':f,'sourceDelay':3/a['fps']+1/b['fps'],'offset':offset}],'clockCertified':False,'coverageCertified':False}
    dump(out,data)
    print('SOURCE_VIDEO '+json.dumps({'frames':len(f),'nonempty':sum(bool(x['candidates']) for x in f),'pairs':pairs,'clockCertified':False}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['archive','full-archive','video']);p.add_argument('paths',nargs='+');p.add_argument('--offset',type=float,default=0);args=p.parse_args()
    if args.mode=='archive':archive(args.paths[0])
    elif args.mode=='full-archive':full_archive(args.paths[0])
    else:video(*args.paths,offset=args.offset)
