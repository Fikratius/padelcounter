import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import cv2 as c,numpy as np,json
from pathlib import Path
root=Path('real13')
for rid,t0 in [(10,156.4),(12,196.1),(17,304.76),(20,356.64)]:
 l=[]
 for cam in (1,2):
  F=50 if cam==1 else 60000/1001
  keys=[int(x.stem.split('-')[-1]) for x in root.glob(f'{rid}-{cam}-*.jpg')]
  if not keys:continue
  imgs=[]
  for t in (t0-.28,t0-.14,t0,t0+.14,t0+.28,t0+.42):
   k=min(keys,key=lambda f:abs(f/F-t))
   f=c.imread(str(root/f'{rid}-{cam}-{k}.jpg'))
   if f is None:continue
   f=c.resize(f,(480,round(f.shape[0]*480/1500)))
   c.putText(f,f'{rid} / {cam}  {k/F:.3f}',(9,24),c.FONT_HERSHEY_SIMPLEX,.65,(30,235,255),2)
   imgs.append(f)
  for i in [0,3]:
   q=np.hstack(imgs[i:i+3]); l.append(c.resize(q,(1350,round(q.shape[0]*1350/q.shape[1]))))
 if l:c.imwrite(str(root/f'sheet-{rid}.jpg'),np.vstack(l))
