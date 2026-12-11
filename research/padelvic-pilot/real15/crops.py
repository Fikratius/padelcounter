import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import cv2 as c,numpy as np,sys
from pathlib import Path
rt=Path('real15');which=set(map(int,sys.argv[1:]))
cases={22:((392.92,393.84),[(690,480,895,795),(680,600,910,980)]),36:((676.65,677.90),[(640,510,960,770),(640,640,970,970)]),42:((790.15,791.50),[(860,437,1195,685),(855,535,1155,860)]),52:((1020.25,1021.48),[(560,340,820,650),(560,410,820,800)])}
for i,((start,end),boxes) in cases.items():
 if which and i not in which: continue
 for cam,box in enumerate(boxes,1):
  F=50 if cam==1 else 60000/1001;a,b=box[:2]; imgs=[]
  frames=sorted((int(x.stem.split('-')[-1]),x) for x in rt.glob(f'{i}-{cam}-*.jpg'))
  for k,x in frames:
   if not start-.02<=k/F<=end+.02 or k%4:continue
   f=c.imread(str(x))[b:box[3],a:box[2]].copy()
   for q in range((a+24)//25*25,box[2],25):
    c.line(f,(q-a,0),(q-a,4),(255,255,255),1)
    c.putText(f,str(q),(q-a,12),0,.3,(255,255,255),1)
   for q in range((b+24)//25*25,box[3],25):
    c.line(f,(0,q-b),(4,q-b),(255,255,255),1)
    c.putText(f,str(q),(1,q-b),0,.3,(255,255,255),1)
   f=c.copyMakeBorder(f,20,1,1,1,c.BORDER_CONSTANT,value=(12,13,16));c.putText(f,f'{k}  {k/F:.3f}',(6,15),0,.43,(60,225,255),1)
   imgs.append(f)
  if imgs:
   while len(imgs)%5:imgs.append(np.zeros_like(imgs[0]))
   c.imwrite(str(rt/f'crop-{i}-{cam}.jpg'),np.vstack([np.hstack(imgs[j:j+5]) for j in range(0,len(imgs),5)]))
