import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import cv2 as c,numpy as np,subprocess as sp,json
from collections import deque
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
P=Path('real14');c.setNumThreads(1)
cal=[{k:np.asarray(v) for k,v in x.items()} for x in json.load(open('calibration.json'))]
A,B=[o['C'] for o in cal]; w=A-B
def detect(cam,r):
 h=810 if cam==1 else 1000
 a=int(r['start']*25); b=int(r['end']*25); allow=np.zeros((h,1500),np.uint8)
 c.fillConvexPoly(allow,np.int32([(505,20),(985,20),(1487,h-8),(15,h-8)]),255)
 cmd=['ffmpeg','-nostdin','-v','error','-threads','2','-ss',str((a-2)/25),'-i',f'real14/head{cam}','-t',str((b-a+5)/25),'-an','-filter_threads','1','-vf','fps=25,scale=1500:-2','-pix_fmt','bgr24','-f','rawvideo','-threads','1','pipe:1']
 q=sp.Popen(cmd,stdout=sp.PIPE); circ=deque(maxlen=3); data={}; out=P/f"clip-{r['id']}-cam{cam}"
 out.mkdir(exist_ok=True)
 for j in range(a-2,b+3):
  bgr=q.stdout.read(h*1500*3)
  if len(bgr)<h*1500*3:break
  f=np.frombuffer(bgr,np.uint8).reshape(h,1500,3)
  hsv=c.cvtColor(f,c.COLOR_BGR2HSV)
  if (j%3==0 or (abs(j/25-r['marker'])<.7 and j%2==0)):c.imwrite(str(out/f'{j}.jpg'),f,[c.IMWRITE_JPEG_QUALITY,90])
  v=hsv[:,:,2].copy()
  color=c.inRange(hsv,(19,40,105),(110,255,255))
  circ.append((j,v,color))
  if len(circ)!=3:continue
  t,z,cm=circ[1];m=c.min(c.absdiff(circ[0][1],z),c.absdiff(circ[2][1],z))
  mask=c.bitwise_and(c.bitwise_and((m>=11).astype(np.uint8)*255,cm),allow)
  pts=[]
  for cnt in c.findContours(mask,c.RETR_EXTERNAL,c.CHAIN_APPROX_SIMPLE)[0]:
   x,y,ww,hh=c.boundingRect(cnt)
   if ww*hh<2 or ww*hh>190 or max(ww,hh)>26:continue
   yy,xx=np.where(mask[y:y+hh,x:x+ww]>0)
   pts.append([round(x+float(xx.mean()),2),round(y+float(yy.mean()),2)])
  data[t]=pts
 q.stdout.close();q.wait();return data
def rays(cam,uv):
 if not len(uv):return np.empty((0,3))
 o=cal[cam]; xy=c.undistortPoints(np.asarray(uv,float).reshape(-1,1,2),o['K'],o['D'])[:,0,:]
 r=np.c_[xy,np.ones(len(xy))]@o['R'];return r/np.linalg.norm(r,axis=1)[:,None]
def pairs(u,v,x,y):
 if not len(u) or not len(v):return []
 a,b=x[:,None,:],y[None,:,:]
 dot=lambda q,v:np.sum(q*v,axis=-1)
 D=dot(a,b); den=np.maximum(1-D*D,1e-8); da=dot(a,w); db=dot(b,w)
 k=(db*D-da)/den;l=(db-da*D)/den
 p=A+k[...,None]*a; q=B+l[...,None]*b
 X=(p+q)*.5;err=np.linalg.norm(p-q,axis=-1)
 ok=(X[...,0]>-.2)&(X[...,0]<10.2)&(X[...,1]>-.18)&(X[...,1]<20.2)&(X[...,2]>-.11)&(X[...,2]<7)&(k>7)&(l>7)&(err<.16)&(den>.001)
 return [(X[i,j],err[i,j],i,j) for i,j in np.argwhere(ok)]
def run(r):
 target=P/f"clip-{r['id']}.json"
 if target.exists():return
 a,b=[detect(cam,r) for cam in [1,2]]
 raw=[a,b]; z={}; opt=[]
 ur={i:rays(0,o) for i,o in a.items()}; vr={i:rays(1,o) for i,o in b.items()}
 for shift in (-1,0,1):
  z={}
  for k,o in a.items():
   j=k+shift
   if j not in b:continue
   z[k]=[(p,e,a[k][u],b[j][v]) for p,e,u,v in sorted(pairs(a[k],b[j],ur[k],vr[j]),key=lambda row:row[1])[:28]]
  obs={}
  for k,cc in z.items():
   if not cc:continue
   C=np.asarray([u[0] for u in cc]);S=np.zeros(len(C));N=np.zeros(len(C))
   for g in (1,2,3,4):
    if not z.get(k-g) or not z.get(k+g):continue
    Pp=np.asarray([u[0] for u in z[k-g]]);Q=np.asarray([u[0] for u in z[k+g]])
    dp=np.linalg.norm(Pp[:,None,:]-C[None,:,:],axis=-1)
    p0,c0=np.where((dp>=.09*g)&(dp<1.6*g+.08))
    if not len(p0):continue
    guess=C[c0]*2-Pp[p0];guess[:,2]-=9.81*(g/25)**2
    dd=np.min(np.linalg.norm(guess[:,None,:]-Q[None,:,:],axis=-1),axis=1)
    vals=np.zeros(len(C));np.maximum.at(vals,c0,np.maximum(0,1-dd/(.13+.024*g)));S+=vals;N+=(vals>.03)
   score=S-np.asarray([t[1] for t in cc])*2.4
   for j in np.argsort(-score):
    if score[j]<.54 or N[j]<1:continue
    p,e,u,v=cc[j]
    obs[k]=dict(t=k/25,frame=k*2,xyz=p.round(4).tolist(),sep=round(float(e),4),a=u,b=v,support=int(N[j]),score=round(float(score[j]),3));break
  opt.append((round(sum(q['score'] for q in obs.values()),4),shift,list(obs.values())))
 opt.sort(key=lambda t:(-t[0],abs(t[1])))
 t,shift,tracks=opt[0]
 target.write_text(json.dumps({**r,'frames':min(len(a),len(b)),'raw_cameras':raw,'tracks':tracks,'shift':shift,'variants':[[k,j,len(x)] for k,j,x in opt]},separators=(',',':')))
 print(r['id'],r['split'],r['marker'],len(a),len(b),shift,len(tracks),flush=True)
import sys
rows=json.loads((P/(sys.argv[1] if len(sys.argv)>1 else 'dev-frozen.json')).read_text())
with ThreadPoolExecutor(int(os.environ.get('JOBS',3))) as pool:list(pool.map(run,rows))
