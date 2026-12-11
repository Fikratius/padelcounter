import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import subprocess as sp
import cv2 as c, numpy as np, json, concurrent.futures, openpyxl
c.setNumThreads(1)
w=openpyxl.load_workbook('../dataset-review/padelvic.xlsx',read_only=True,data_only=True)
R=[(int(r[0]),int(r[1]),int(r[2])) for r in list(w['Plays'].values)[1:] if isinstance(r[1],(int,float)) and isinstance(r[2],(int,float))]
def run(i):
 H=810 if i==1 else 1000
 previous=json.load(open(f'bulk/fast{i}.json'))
 total=R[-1][2]//2+14
 all=previous['ball']+[[] for _ in range(total-len(previous['ball']))]
 ys=previous['motion']+[0]*(total-len(previous['motion']))
 reds=previous['shirts']+[[[0,0,0],[0,0,0]] for _ in range(total-len(previous['shirts']))]
 allow=np.zeros((H,1500),dtype=np.uint8)
 c.fillConvexPoly(allow,np.int32([(505,18),(985,18),(1485,H-4),(25,H-4)]),255)
 completed=[]
 for rid,start,end in R[20:]:
  a=max(0,start//2-5); b=min(total-1,end//2+6)
  cmd=['ffmpeg','-nostdin','-v','error','-threads','3','-ss',str(a/25),'-i',f'real10/full/head{i}','-t',str((b-a+1)/25),'-an','-filter_threads','2','-vf','fps=25,scale=1500:-2','-pix_fmt','bgr24','-f','rawvideo','-threads','1','pipe:1']
  proc=sp.Popen(cmd,stdout=sp.PIPE)
  prev=None;pre=None
  for k in range(a,b+1):
   raw=proc.stdout.read(H*1500*3)
   if len(raw)<H*1500*3:break
   f=np.frombuffer(raw,dtype=np.uint8).reshape(H,1500,3)
   hsv=c.cvtColor(f,c.COLOR_BGR2HSV)
   gray=hsv[:,:,2].copy()
   if prev is None: prev=gray;pre=gray
   d=c.min(c.absdiff(gray,prev),c.absdiff(gray,pre))
   mask=c.bitwise_and(c.inRange(hsv,(25,46,130),(100,255,255)),c.bitwise_and(c.threshold(d,10,255,c.THRESH_BINARY)[1],allow))
   blobs=[]
   for cnt in c.findContours(mask,c.RETR_EXTERNAL,c.CHAIN_APPROX_SIMPLE)[0]:
     x,y,ww,hh=c.boundingRect(cnt)
     if ww*hh>=3 and max(ww,hh)<=18 and ww*hh<=135:blobs.append([x+(ww-1)*.5,y+(hh-1)*.5,ww*hh])
   all[k]=blobs;ys[k]=c.countNonZero(c.threshold(c.bitwise_and(d,allow),30,255,c.THRESH_BINARY)[1])
   pre,prev=prev,gray
  proc.stdout.close();code=proc.wait()
  if k>=end//2:completed.append(rid)
  print(i,rid,k,b,code,flush=True)
  if rid in (30,40,50,54):
   json.dump({'ball':all,'motion':ys,'shirts':reds,'completed':completed},open(f'real10/full/fast{i}-{rid}.json','w'))
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(2) as ex:list(ex.map(run,(1,2)))
