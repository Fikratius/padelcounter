import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import cv2 as c, numpy as np, json,subprocess as sp,itertools as it, concurrent.futures, pathlib
c.setNumThreads(1)
root=pathlib.Path('real13')
cal=[{k:np.asarray(v) for k,v in x.items()} for x in json.load(open('calibration.json'))]
spec={10:(155.9,158.1),12:(195.35,196.95),17:(304,305.6),20:(356.12,357.25)}
def run(z):
 (i,(start,end)),cam=z; F=50 if cam==1 else 60000/1001; H=810 if cam==1 else 1000
 a=int((start-.24)*F); b=int((end+.24)*F)
 # Use PTS-accurate seeking to a source frame instant (minus tiny guard).
 cmd=['ffmpeg','-nostdin','-v','error','-threads','3','-ss',str(max(0,(a-.02)/F)),'-i',f'real10/full/head{cam}','-an','-t',str((b-a+1)/F),'-filter_threads','1','-vf','scale=1500:-2','-fps_mode','passthrough','-pix_fmt','bgr24','-f','rawvideo','-threads','1','pipe:1']
 q=sp.Popen(cmd,stdout=sp.PIPE)
 frames=[]
 for k in range(a,b+1):
  raw=q.stdout.read(1500*H*3)
  if len(raw)<1500*H*3:break
  frames.append(np.frombuffer(raw,np.uint8).reshape(H,1500,3))
 q.stdout.close();q.wait()
 sets={}
 (lo,hi)=(int(start*F),int(end*F))
 allow=np.zeros((H,1500),np.uint8)
 c.fillConvexPoly(allow,np.int32([(500,25),(1000,25),(1490,H-8),(9,H-8)]),255)
 for j in range(max(2,lo-a),min(hi-a+1,len(frames)-2)):
  k=a+j; f=frames[j]
  hsv=c.cvtColor(f,c.COLOR_BGR2HSV)
  prev,next=frames[j-2],frames[j+2]
  motion=c.min(np.max(c.absdiff(f,prev),2),np.max(c.absdiff(f,next),2))
  color=c.inRange(hsv,(21,46,99),(95,255,255))
  m=c.bitwise_and(c.bitwise_and((motion>=11).astype(np.uint8)*255,color),allow)
  pts=[]
  for cnt in c.findContours(m,c.RETR_EXTERNAL,c.CHAIN_APPROX_SIMPLE)[0]:
   x,y,w,h=c.boundingRect(cnt)
   if not (w*h>=2 and w*h<=196 and max(w,h)<=20):continue
   crop=m[y:y+h,x:x+w]>0; ys,xs=np.where(crop)
   pts.append([round(x+float(xs.mean()),2),round(y+float(ys.mean()),2),int(crop.sum())])
  sets[k]=pts
  if k%2==0:
   c.imwrite(str(root/f'{i}-{cam}-{k}.jpg'),f,[c.IMWRITE_JPEG_QUALITY,90])
 (root/f'cand-{i}-{cam}.json').write_text(json.dumps(sets))
 print(i,cam,len(sets),sum(map(len,sets.values())),flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as e:list(e.map(run,it.product(spec.items(),(1,2))))
