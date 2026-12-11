import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import cv2 as c, numpy as np, json
from pathlib import Path
rt=Path('real13'); anchors=json.loads((rt/'anchors.json').read_text()); calib=json.load(open('calibration.json'))
def points(i,n,an):
 an=np.array(an); fs=an[:,0]; out={}
 if i==17:return {int(a):[float(x),float(y)] for a,x,y in an}
 for frac in range(int(fs[0]),int(fs[-1])+1):
  j=np.searchsorted(fs,frac)
  if (j>=len(fs) or fs[j]!=frac) and (j==0 or j>=len(fs) or fs[j]-fs[j-1]>(6 if i!=10 else 9)):continue
  xy=[np.interp(frac,fs,an[:,p]) for p in (1,2)]
  if not (rt/f'{i}-{n}-{frac}.jpg').exists():continue
  f=c.imread(str(rt/f'{i}-{n}-{frac}.jpg'))
  if f is None:continue
  x,y=map(round,xy); rad=8 if i!=10 else 12
  L=max(0,x-rad);T=max(0,y-rad);hsv=c.cvtColor(f[T:y+rad+1,L:x+rad+1],c.COLOR_BGR2HSV)
  mask=c.inRange(hsv,(19,37,105),(103,255,255))
  opts=[]
  for cnt in c.findContours(mask,c.RETR_EXTERNAL,c.CHAIN_APPROX_SIMPLE)[0]:
   bx,by,w,h=c.boundingRect(cnt)
   if w*h<3 or w*h>200:continue
   yy,xx=np.where(mask[by:by+h,bx:bx+w]>0); a=L+bx+xx.mean();b=T+by+yy.mean();distance=np.hypot(a-xy[0],b-xy[1])
   if distance<=rad*.93:opts.append((distance-.15*np.log(w*h),a,b))
  if opts:
   _,a,b=min(opts); out[frac]=[round(float(a),2),round(float(b),2)]
 return out
def tri(u,v):
 O=[]
 for j,uv in enumerate((u,v)):
  q=calib[j];n=c.undistortPoints(np.asarray(uv,dtype=float).reshape(1,1,2),np.array(q['K']),np.array(q['D']))[0,0]
  r=np.array([*n,1.])@np.array(q['R']);r/=np.linalg.norm(r)
  O.append((np.array(q['C']),r))
 (A,a),(B,b)=O
 depth=np.linalg.lstsq(np.c_[a,-b],B-A,rcond=None)[0]
 p,q=A+depth[0]*a,B+depth[1]*b
 return (p+q)*.5,np.linalg.norm(p-q)
all={}
for k,vs in anchors.items():
 i=int(k); a,b=points(i,1,vs['1']),points(i,2,vs['2'])
 def run(offset):
  data=[]
  for f1,u in a.items():
   f2=round((f1/50+offset)*60000/1001)
   if f2 not in b:continue
   v=b[f2]; xyz,e=tri(u,v)
   allowed=e<.13 and -.17<=xyz[2]<6 and -.2<xyz[0]<10.2 and -.2<xyz[1]<20.2
   data.append(dict(frame=f1,t=f1/50,gopro_frame=f2,a=u,b=v,xyz=xyz.round(4).tolist(),sep=round(float(e),4),accepted=bool(allowed)))
  return data
 trials={o:run(o) for o in [-.04,-.02,0,.02,.04,.06,.08]}
 # Pick by supported correspondences and ray error, never by whether it awards points.
 def cost(rows):return sum(max(0,1-p['sep']/.13) for p in rows if p['accepted'])
 off=max(trials,key=lambda o:cost(trials[o])); data=trials[off]
 all[i]={'offset':off,'observations':data,'panasonic':a,'gopro':b,'variants':{str(x):trials[x] for x in trials}}
 print(i,len(a),len(b),[(x,round(cost(p),1),sum(e['accepted'] for e in p)) for x,p in trials.items()])
 print([(p['t'],[round(x,2) for x in p['xyz']]) for p in data if p['accepted']])
(rt/'refined.json').write_text(json.dumps(all,ensure_ascii=False))
