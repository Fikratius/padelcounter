import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import cv2 as c, numpy as np,json
c.setNumThreads(1)
D=json.load(open('track1.json'))
T={x['frame']:x for x in D['tracks']}
frames=[651,655,661,667,673,1829,1841,1842,1845,1848,1850]
cams=[c.VideoCapture(f'work{i}.mp4') for i in [1,2]]
grid=[]
for k in frames:
 if k not in T:continue
 out=[];r=T[k]
 for i,cap in enumerate(cams):
  cap.set(c.CAP_PROP_POS_FRAMES,k+i*D['offset_frames']); ok,f=cap.read()
  if not ok:continue
  x,y=map(int,r['ab'[i]]); zoom=c.resize(f[y-28:y+28,x-46:x+46],(368,224))
  c.circle(zoom,(184,112),22,(0,0,240),1)
  c.putText(zoom,f'{r["t"]:.2f} {i+1} z={r["xyz"][2]:.2f}',(5,20),c.FONT_HERSHEY_SIMPLEX,.56,(255,255,255),1,c.LINE_AA)
  out.append(zoom)
 if len(out)==2:grid.append(np.hstack(out))
c.imwrite('crop_finish.jpg',np.vstack(grid))
