import json, math, sys, subprocess, time
from pathlib import Path
import cv2 as cv
import numpy as np

def generate(root, rid, cap=8, motion=False):
    root=Path(root)
    cal=[{k:np.asarray(v) for k,v in x.items()} for x in json.loads((root/'calibration.json').read_text())]
    A,B=[q['C'] for q in cal]; w=A-B
    def rays(cam,uv):
        if not uv:return np.empty((0,3))
        o=cal[cam]; xy=cv.undistortPoints(np.asarray(uv,float)[:,:2].reshape(-1,1,2),o['K'],o['D'])[:,0,:]; r=np.c_[xy,np.ones(len(xy))]@o['R'];return r/np.linalg.norm(r,axis=1)[:,None]
    a,b=[{int(k):v for k,v in json.loads((root/f'real13/cand-{rid}-{cam}.json').read_text()).items()} for cam in (1,2)]
    raw=json.loads((root/f'real13/stereo-{rid}.json').read_text()); off=raw['offset']; ra={k:rays(0,v) for k,v in a.items()};rb={k:rays(1,v) for k,v in b.items()}
    def pixel_support(data):
        scores={}
        for k,cs in data.items():
            v=[]
            for p in cs:
                bests=[]
                for g in (1,2,3):
                    best=0.
                    for l in data.get(k-g,[]):
                        speed=math.dist(l[:2],p[:2])/g
                        if not .6<=speed<=45:continue
                        guess=(2*p[0]-l[0],2*p[1]-l[1])
                        for r in data.get(k+g,[]):
                            best=max(best,1-math.dist(guess,r[:2])/(4+2*g))
                    bests.append(best)
                v.append(sum(bests)/3)
            scores[k]=v
        return scores
    sa,sb=(pixel_support(a),pixel_support(b)) if motion else ({},{})
    frames=[]; total=0; truncated=0
    for k in range(min(a),max(a)+1):
        j=round((k/50+off)*60000/1001); x=ra.get(k); y=rb.get(j); cs=[]
        if x is not None and y is not None and len(x) and len(y):
            u,v=x[:,None,:],y[None,:,:]; D=np.sum(u*v,axis=-1); den=np.maximum(1-D*D,1e-8); da=np.sum(u*w,axis=-1); db=np.sum(v*w,axis=-1); s=(db*D-da)/den;l=(db-da*D)/den;p=A+s[...,None]*u;q=B+l[...,None]*v;X=(p+q)*.5;err=np.linalg.norm(p-q,axis=-1)
            ok=(X[...,0]>-.2)&(X[...,0]<10.2)&(X[...,1]>-.18)&(X[...,1]<20.2)&(X[...,2]>=-.05)&(X[...,2]<6)&(s>7)&(l>7)&(err<.135)&(den>.001)
            pairs=sorted(((int(i),int(h),float(err[i,h])) for i,h in np.argwhere(ok)),key=lambda row:row[2] if not motion else row[2]/.135-.7*(sa[k][row[0]]+sb[j][row[1]])); total+=len(pairs); truncated+=max(0,len(pairs)-cap)
            for i,h,e in pairs[:cap]:
                # smooth=2 is ONLY the compatibility gate bypass for raw geometry;
                # score is a geometric/motion ranking proxy, not detector probability.
                cs.append(dict(xyz=X[i,h].tolist(),sep=e,score=(.95-.2*e/.135 if not motion else .55+.35*(sa[k][i]+sb[j][h])/2+.1*(1-e/.135)),smooth=2,frame=k,gopro_frame=j,a=a[k][i][:2],b=b[j][h][:2]))
        frames.append(dict(t=k/50,frame=k,candidates=cs))
    old=[dict(t=int(k)/50,frame=int(k),candidates=v) for k,v in sorted(raw['obs'].items(),key=lambda x:int(x[0]))]
    return old,frames,dict(offset=off,pairs=total,truncated=truncated)

def evaluate(marks,frames,decisions):
    lookup={f['frame']:f['candidates'] for f in frames}; outputs={1:{},2:{}}; oracle={1:{},2:{}}
    for f in frames:
        for c in f['candidates']:
            for cam,key,fk in [(1,'a','frame'),(2,'b','gopro_frame')]:oracle[cam].setdefault(c[fk],[]).append(c[key])
    for d in decisions:
        cs=lookup[d['frame']];c=next((x for x in cs if x['xyz']==d['xyz']),None)
        if c is None:raise ValueError('lost provenance')
        for cam,key,fk in [(1,'a','frame'),(2,'b','gopro_frame')]:outputs[cam].setdefault(c[fk],[]).append(c[key])
    out=dict(marks=0,oracle15=0,selected15=0,selected5=0,selected10=0,selected_wrong=0,missing=0,ambiguous=0)
    for cam,rows in marks.items():
        for f,x,y in rows:
            out['marks']+=1
            if any(math.dist((x,y),p)<=15 for p in oracle[int(cam)].get(f,[])):out['oracle15']+=1
            ps=outputs[int(cam)].get(f,[])
            if not ps:out['missing']+=1;continue
            if len(ps)!=1:out['ambiguous']+=1;continue
            d=math.dist((x,y),ps[0]);out['selected15']+=d<=15;out['selected10']+=d<=10;out['selected5']+=d<=5;out['selected_wrong']+=d>15
    return out

def main(root, output):
    marks=json.loads((Path(root)/'real13/anchors.json').read_text());result=[]
    for rid,labels in marks.items():
        start=time.perf_counter();old,new,stats=generate(root,rid);ms=(time.perf_counter()-start)*1000
        _,motion,_=generate(root,rid,motion=True)
        for name,fs in [('archive',old),('geometry8',new),('geometry1',[{**f,'candidates':f['candidates'][:1]} for f in new]),('motion8',motion),('motion1',[{**f,'candidates':f['candidates'][:1]} for f in motion])]:
            p=subprocess.run(['node',str(Path(__file__).with_name('stereo-mht-run.js'))],input=json.dumps(fs),text=True,capture_output=True,check=True);r=json.loads(p.stdout)
            result.append(dict(id=int(rid),mode=name,**stats,geometryMs=ms,frames=len(fs),nonempty=sum(bool(f['candidates']) for f in fs),decisions=len(r['decisions']),checks=r['checks'],peak=r['peak'],overflow=r['overflow'],ms=r['ms'],**evaluate(labels,fs,r['decisions'])))
    Path(output).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main(*sys.argv[1:])
