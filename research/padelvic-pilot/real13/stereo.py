import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import cv2 as cv,numpy as np,json,sys
from pathlib import Path
from functools import lru_cache
root=Path('real13')
cal=[{k:np.asarray(v) for k,v in x.items()} for x in json.load(open('calibration.json'))]
A,B=[o['C'] for o in cal]; w=A-B
def rays(cam,uv):
 if not len(uv):return np.empty((0,3))
 o=cal[cam]; xy=cv.undistortPoints(np.asarray(uv,float)[:,:2].reshape(-1,1,2),o['K'],o['D'])[:,0,:]
 r=np.c_[xy,np.ones(len(xy))]@o['R'];return r/np.linalg.norm(r,axis=1)[:,None]
def pairs(u,v,x,y):
 if not len(u) or not len(v):return []
 a,b=x[:,None,:],y[None,:,:]
 dot=lambda q,v:np.sum(q*v,axis=-1)
 D=dot(a,b); den=np.maximum(1-D*D,1e-8); da=dot(a,w); db=dot(b,w)
 k=(db*D-da)/den;l=(db-da*D)/den
 p=A+k[...,None]*a; q=B+l[...,None]*b
 X=(p+q)*.5;err=np.linalg.norm(p-q,axis=-1)
 ok=(X[...,0]>-.2)&(X[...,0]<10.2)&(X[...,1]>-.18)&(X[...,1]<20.2)&(X[...,2]>-.11)&(X[...,2]<6)&(k>7)&(l>7)&(err<.135)&(den>.001)
 return [(X[i,j],err[i,j],i,j) for i,j in np.argwhere(ok)]
def chains(ids,a,b,off):
 rays1={i:rays(0,u) for i,u in a.items()}
 rays2={i:rays(1,v) for i,v in b.items()}
 z={}
 for k in ids:
  j=round((k/50+off)*60000/1001)
  if k not in a or j not in b:continue
  z[k]=[(p,e,a[k][u],b[j][v],j) for p,e,u,v in pairs(a[k],b[j],rays1[k],rays2[j])]
 obs={}; proposals=[]
 for k,c in z.items():
  if not c:continue
  C=np.array([p[0] for p in c]);score=np.zeros(len(c)); hits=np.zeros(len(c))
  for g in range(1,7):
   if not z.get(k-g) or not z.get(k+g):continue
   P=np.array([p[0] for p in z[k-g]]);Q=np.array([p[0] for p in z[k+g]])
   dis=np.linalg.norm(P[:,None,:]-C[None,:,:],axis=-1)
   pp,cc=np.where((dis>.046*g)&(dis<.95*g+.13))
   if not len(pp):continue
   guess=C[cc]*2-P[pp];guess[:,2]-=9.81*(g/50)**2
   dd=np.min(np.linalg.norm(guess[:,None,:]-Q[None,:,:],axis=-1),axis=1)
   vals=np.zeros(len(c)); np.maximum.at(vals,cc,np.maximum(0,1-dd/(.13+.023*g))); score+=vals
   hits+=(vals>0)
  feats=[]
  for j,(p,e,u,v,f2) in enumerate(c):
   if hits[j]>=2 and score[j]>.6:
    val=score[j] - e*4
    feats.append(dict(frame=k,t=k/50,gopro_frame=f2,xyz=[round(float(t),4) for t in p],sep=round(float(e),4),a=u[:2],b=v[:2],score=round(float(val),3),smooth=int(hits[j])))
  if feats: obs[k]=sorted(feats,key=lambda f:-f['score'])[:4]
 return obs
for rid in (10,12,17,20):
 a,b=[{int(k):v for k,v in json.loads((root/f'cand-{rid}-{cam}.json').read_text()).items()} for cam in (1,2)]
 test=[]
 for off in (-.06,-.04,-.02,0,.02,.04,.06):
  z=chains(list(a),a,b,off)
  test.append((round(sum(max(0,x[0]['score']) for x in z.values()),3),off,z))
 test.sort(key=lambda t:-t[0]);s,off,z=test[0]
 (root/f'stereo-{rid}.json').write_text(json.dumps({'offset':off,'alternatives':[[s,o,len(z)] for s,o,z in test],'obs':z}))
 print(rid,[(s,o,len(z)) for s,o,z in test])
 for k,v in z.items(): print(k,k/50,[(x['xyz'],x['a'],x['b'],x['score']) for x in v])
