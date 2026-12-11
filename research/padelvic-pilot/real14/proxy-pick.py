import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import cv2 as c,numpy as np,glob,json,sys
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
c.setNumThreads(1)
src=sorted(glob.glob('real14/proxy_*.jpg'));all=[];prev=None
roi=None
for p in src:
 f=c.imread(p)
 if f is None:break
 f=c.cvtColor(f,c.COLOR_BGR2GRAY)
 if roi is None:
  roi=np.zeros(f.shape,np.uint8);c.fillConvexPoly(roi,np.int32([[235,130],[510,130],[710,390],[40,390]]),255)
 if prev is None:prev=f
 x=c.absdiff(f,prev);y=c.bitwise_and((x>=24).astype(np.uint8)*255,roi)
 all.append(c.countNonZero(y));prev=f
y=gaussian_filter1d(np.array(all,float),1)
z=[];last=-50
for k in range(10,len(y)-8):
 t=1053+k/4
 # Strong player motion followed by quiet is a candidate, not an outcome.
 if not (y[k-10:k+1].max()>np.quantile(y,.60) and y[k:k+6].mean()<np.quantile(y,.30) and y[k-5:k].mean()>np.quantile(y,.52) and k-last>=28):continue
 if np.argmax(y[max(0,k-20):k])<1:continue
 z.append({'id':101+len(z),'start':round(t-5.,3),'end':round(t+1.,3),'marker':t,'split':'development' if t<1200 else 'holdout','selection':'player_motion_drop'})
 last=k
print(len(y),'frames',len(z),np.quantile(y,[0,.25,.5,.75,.9,1]));print([(x['id'],x['marker'],x['split']) for x in z])
Path('real14/proposed.json').write_text(json.dumps(z,indent=2))
