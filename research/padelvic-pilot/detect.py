import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import cv2 as c, numpy as np, json, concurrent.futures
c.setNumThreads(1)
def run(i):
 cap=c.VideoCapture(f'work{i}.mp4')
 ys=[];all=[]; prev=None;pre=None
 while True:
  ok,f=cap.read()
  if not ok:break
  b,g,r=[a.astype(np.int16) for a in c.split(f)]
  gray=c.cvtColor(f,c.COLOR_BGR2GRAY)
  if prev is None: prev=gray;pre=gray
  d=np.minimum(c.absdiff(gray,prev),c.absdiff(gray,pre))
  # exclude extreme non court areas; slight surface margin
  allow=np.zeros_like(gray)
  c.fillConvexPoly(allow,np.int32([(505,18),(985,18),(1485,gray.shape[0]-4),(25,gray.shape[0]-4)]),1)
  mask=((g>125)&(r>110)&(g-b>15)&(r-b>12)&(g>=r-4)&(d>9)&(allow>0)).astype(np.uint8)
  cnt,_,s,cent=c.connectedComponentsWithStats(mask)
  a=[]
  for row,(x,y) in zip(s[1:],cent[1:]):
   X,Y,w,h,area=[int(v) for v in row]
   if 2<=area<=100 and w<=18 and h<=18:
    a.append([round(x,2),round(y,2),area,round(float(np.max(g[Y:Y+h,X:X+w]-b[Y:Y+h,X:X+w])),1)])
  all.append(a); ys.append(round(np.sum((c.absdiff(gray,prev)>30)&(allow>0))/1000,3))
  pre,prev=prev,gray
 json.dump({'ball':all,'motion':ys},open(f'detect{i}.json','w'))
 print(i,len(all),np.mean([len(a) for a in all]))
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(2) as ex:list(ex.map(run,(1,2)))
