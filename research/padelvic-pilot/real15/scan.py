import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import cv2 as c,numpy as np,subprocess as s,json,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
p=Path('real15');rs=json.load(open('real10/results.json'));c.setNumThreads(1)
ids=list(map(int,sys.argv[1:])) or [22,24,28,31,33,36,39,42,45,46,48,50,51,52]
def run(id):
 r=rs[id-1];t=r['endframe']/50;left=t-1.42; n=16; grid=[]
 for cam in (1,2):
  h=324 if cam==1 else 400; w=600
  cmd=['ffmpeg','-nostdin','-v','error','-threads','2','-ss',str(left),'-i',f'real14/head{cam}','-t',str(n/5),'-an','-filter_threads','1','-vf',f'fps=5,scale={w}:{h}','-pix_fmt','bgr24','-f','rawvideo','-threads','1','pipe:1']
  q=s.Popen(cmd,stdout=s.PIPE);frames=[]
  for k in range(n):
   z=q.stdout.read(w*h*3)
   if len(z)<w*h*3:break
   f=np.frombuffer(z,np.uint8).reshape(h,w,3).copy()
   t1=left+k/5
   c.putText(f,f'{id}-{cam} {t1:.2f} ({t1-t:+.2f})',(10,22),0,.62,(35,225,255),2)
   f=c.resize(f,(400,round(h*400/w)));frames.append(f)
  q.stdout.close();q.wait()
  if not frames:continue
  while len(frames)%4:frames.append(np.zeros_like(frames[0]))
  grid+= [np.hstack(frames[i:i+4]) for i in range(0,len(frames),4)]
 if grid:c.imwrite(str(p/f'tail-{id}.jpg'),np.vstack(grid),[c.IMWRITE_JPEG_QUALITY,80])
 print(id,t,flush=True)
with ThreadPoolExecutor(4) as e:list(e.map(run,ids))
