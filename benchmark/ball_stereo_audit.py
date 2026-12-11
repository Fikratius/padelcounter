import json,sys,math
from pathlib import Path
import cv2 as cv
import numpy as np

def run(root):
 root=Path(root); cal=[{k:np.asarray(v) for k,v in x.items()} for x in json.loads((root/'calibration.json').read_text())]; A,B=[q['C'] for q in cal]; w=A-B
 def rays(cam,uv):
  if not uv:return np.empty((0,3))
  o=cal[cam]; xy=cv.undistortPoints(np.asarray(uv,float)[:,:2].reshape(-1,1,2),o['K'],o['D'])[:,0,:]; r=np.c_[xy,np.ones(len(xy))]@o['R'];return r/np.linalg.norm(r,axis=1)[:,None]
 def pairs(x,y):
  if not len(x) or not len(y):return []
  a,b=x[:,None,:],y[None,:,:]; D=np.sum(a*b,axis=-1); den=np.maximum(1-D*D,1e-8); da=np.sum(a*w,axis=-1); db=np.sum(b*w,axis=-1); k=(db*D-da)/den;l=(db-da*D)/den;p=A+k[...,None]*a;q=B+l[...,None]*b;X=(p+q)*.5;err=np.linalg.norm(p-q,axis=-1)
  ok=(X[...,0]>-.2)&(X[...,0]<10.2)&(X[...,1]>-.18)&(X[...,1]<20.2)&(X[...,2]>-.11)&(X[...,2]<6)&(k>7)&(l>7)&(err<.135)&(den>.001)
  return sorted(((int(i),int(j),float(err[i,j])) for i,j in np.argwhere(ok)),key=lambda row:row[2])
 anchors=json.loads((root/'real13/anchors.json').read_text()); results=[]
 for rid,marks in anchors.items():
  a,b=[{int(k):v for k,v in json.loads((root/f'real13/cand-{rid}-{cam}.json').read_text()).items()} for cam in (1,2)]; ra={k:rays(0,v) for k,v in a.items()};rb={k:rays(1,v) for k,v in b.items()}; off=json.loads((root/f'real13/stereo-{rid}.json').read_text())['offset']; trials=[]
  for offset in sorted(set([off,-.08,-.06,-.04,-.02,0,.02,.04,.06,.08])):
   pa,pb={},{};pa8,pb8={},{};pa1,pb1={},{};count=0
   for k,x in ra.items():
    j=round((k/50+offset)*60000/1001)
    if j not in rb:continue
    for rank,(u,v,e) in enumerate(pairs(x,rb[j])):
     pa.setdefault(k,[]).append(a[k][u]);pb.setdefault(j,[]).append(b[j][v]);count+=1
     if rank<8:pa8.setdefault(k,[]).append(a[k][u]);pb8.setdefault(j,[]).append(b[j][v])
     if rank==0:pa1.setdefault(k,[]).append(a[k][u]);pb1.setdefault(j,[]).append(b[j][v])
   # Labels used ONLY to measure oracle coverage, never choose offset or candidate.
   def hit(pa,pb):return sum(any(math.dist((x,y),p[:2])<=15 for p in (pa if cam=='1' else pb).get(f,[])) for cam,ms in marks.items() for f,x,y in ms)
   trials.append({'offset':offset,'pairs':count,'frames_with_pairs':len(pa),'anchor_hits_15px':hit(pa,pb),'top8_hits':hit(pa8,pb8),'top1_hits':hit(pa1,pb1)})
  results.append({'id':int(rid),'archive_offset':off,'marks':sum(map(len,marks.values())),'trials':trials})
 return results
if __name__=='__main__':
 r=run(sys.argv[1]);Path(sys.argv[2]).write_text(json.dumps({'rows':r,'limitations':['Geometric oracle only, no selected track','Fixed calibration and candidate lists; offset sweep diagnostic only; manual labels not used to select production offset','Same development clips']},indent=2));print(json.dumps(r))
