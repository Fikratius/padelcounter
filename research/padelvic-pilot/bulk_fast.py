import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import subprocess as sp
import cv2 as c, numpy as np, json, concurrent.futures
c.setNumThreads(1)
def run(i):
 H=810 if i==1 else 1000
 cmd=['ffmpeg','-nostdin','-v','error','-threads','3','-i',f'bulk/head{i}','-t','357.2','-an','-filter_threads','2','-vf','fps=25,scale=1500:-2','-pix_fmt','bgr24','-f','rawvideo','-threads','1','pipe:1']
 proc=sp.Popen(cmd,stdout=sp.PIPE)
 ys=[];all=[];reds=[]; prev=None;pre=None
 while True:
  raw=proc.stdout.read(H*1500*3)
  if len(raw)<H*1500*3:break
  f=np.frombuffer(raw,dtype=np.uint8).reshape(H,1500,3)
  hsv=c.cvtColor(f,c.COLOR_BGR2HSV)
  gray=hsv[:,:,2].copy()
  if prev is None:
   prev=gray;pre=gray
   allow=np.zeros_like(gray)
   c.fillConvexPoly(allow,np.int32([(505,18),(985,18),(1485,gray.shape[0]-4),(25,gray.shape[0]-4)]),255)
  d=c.min(c.absdiff(gray,prev),c.absdiff(gray,pre))
  mask=c.bitwise_and(c.inRange(hsv,(25,46,130),(100,255,255)),c.bitwise_and(c.threshold(d,10,255,c.THRESH_BINARY)[1],allow))
  a=[]
  for cnt in c.findContours(mask,c.RETR_EXTERNAL,c.CHAIN_APPROX_SIMPLE)[0]:
   x,y,w,h=c.boundingRect(cnt)
   if (w*h>=3 and max(w,h)<=18 and w*h<=135):
    a.append([x+(w-1)*.5,y+(h-1)*.5,w*h])
  all.append(a); ys.append(c.countNonZero(c.threshold(c.bitwise_and(d,allow),30,255,c.THRESH_BINARY)[1]))
  sy=208 if i==1 else 264; ey=468 if i==1 else 565
  roi=hsv[sy:ey,425:1060]
  red=c.inRange(roi,(0,120,105),(9,255,255))|c.inRange(roi,(171,110,105),(179,255,255)); orange=c.inRange(roi,(9,150,155),(24,255,255))
  centers=[]
  for m in (red,orange):
   con=max(c.findContours(m,c.RETR_EXTERNAL,c.CHAIN_APPROX_SIMPLE)[0],key=c.contourArea,default=None)
   x,y,w,h=c.boundingRect(con) if con is not None else (0,0,0,0)
   centers.append([425+x+w*.5,sy+y+h*.5, w*h])
  reds.append(centers)
  pre,prev=prev,gray
  if len(all)%1500==0:print(i,len(all),flush=True)
 json.dump({'ball':all,'motion':ys,'shirts':reds},open(f'bulk/fast{i}.json','w'))
 print(i,len(all),np.mean([len(a) for a in all]))
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(2) as ex:list(ex.map(run,(1,2)))
