import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import cv2 as c,numpy as np,json
from pathlib import Path
p=Path('real13')
cases={
12:((195.76,196.84),[(790,350,905,460),(780,445,900,570)]),
17:((304.24,305.24),[(665,245,835,375),(645,320,835,480)]),
20:((356.48,357.08),[(1040,360,1270,510),(1040,440,1300,655)]),
10:((156.46,157.52),[(810,200,970,640),(790,295,995,850)])}
for i,((start,end),boxes) in cases.items():
 for cam,box in enumerate(boxes,1):
  F=50 if cam==1 else 60000/1001;a,b=box[:2]; imgs=[]
  frames=sorted((int(x.stem.split('-')[-1]),x) for x in p.glob(f'{i}-{cam}-*.jpg'))
  for k,x in frames:
   if not start-.02<=k/F<=end+.02:continue
   if i==10 and k%4:continue
   orig=c.imread(str(x));f=orig[b:box[3],a:box[2]].copy()
   for q in range((a+24)//25*25,box[2],25):
    c.line(f,(q-a,0),(q-a,4),(255,255,255),1)
    c.putText(f,str(q),(q-a,12),0,.3,(255,255,255),1)
   for q in range((b+24)//25*25,box[3],25):
    c.line(f,(0,q-b),(4,q-b),(255,255,255),1)
    c.putText(f,str(q),(1,q-b),0,.3,(255,255,255),1)
   if i!=10:f=c.resize(f,None,fx=1.6,fy=1.6,interpolation=c.INTER_CUBIC)
   f=c.copyMakeBorder(f,20,1,1,1,c.BORDER_CONSTANT,value=(12,13,16));c.putText(f,f'{k}  {k/F:.3f}',(6,15),0,.43,(60,225,255),1)
   imgs.append(f)
  if imgs:
   while len(imgs)%5:imgs.append(np.zeros_like(imgs[0]))
   c.imwrite(str(p/f'crop-{i}-{cam}.jpg'),np.vstack([np.hstack(imgs[j:j+5]) for j in range(0,len(imgs),5)]))
