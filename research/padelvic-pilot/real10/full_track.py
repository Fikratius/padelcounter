import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
limit=int(sys.argv[1]) if len(sys.argv)>1 else 54
import cv2 as cv,numpy as np,openpyxl,json
from scipy.signal import correlate
from scipy.ndimage import gaussian_filter1d
J=lambda p: json.load(open(p))
d=[J(f'real10/full/fast1-{limit}.json'),J(f'real10/full/fast2-{limit}.json')];cal=[{k:np.array(v) for k,v in c.items()} for c in J('calibration.json')]
n=min(len(a['motion']) for a in d)
def score_shift(start,end,j):
 a,b=[gaussian_filter1d(np.asarray(x['motion'],float),2) for x in d]
 ks=np.arange(start,end)
 return np.corrcoef(a[ks],b[ks+j])[0,1]
offset_stats={}
for l,r in [(30,675),(725,1560),(1600,n-21),(30,n-21)]:
 sc=[(score_shift(l,r,j),j) for j in range(-15,16)]
 offset_stats[f'{l/25:.1f}–{r/25:.1f}']=list(max(sc))
off=int(os.environ.get('OFFSET',0))
valid=[i for i in range(5000,n-10) if min(d[0]['motion'][i],d[1]['motion'][i])>0]
for a,b in [(9000,15000),(15000,24000),(24000,n-12)]:
 ix=np.array([i for i in valid if a<=i<b]);
 if len(ix):
  scores=[(float(np.corrcoef(np.asarray(d[0]['motion'])[ix],np.asarray(d[1]['motion'])[ix+k])[0,1]),k) for k in range(-2,3)];print('suffix sync rough',a/25,b/25,sorted(scores,reverse=True)[:3])
print('visual sync',offset_stats,'shift',off)
def ray(c,px):
 if not len(px):return np.empty((0,3))
 px=cv.undistortPoints(np.asarray(px,dtype=float)[:,:2,None].transpose(0,2,1),c['K'],c['D'])[:,0,:]
 ray=np.c_[px,np.ones(len(px))]@c['R']
 return ray/np.linalg.norm(ray,axis=1)[:,None]
rays=[[ray(c,p) for p in di['ball'][:n]] for c,di in zip(cal,d)]
def stereo(i):
 a,b=rays[0][i],rays[1][i+off]
 if not len(a) or not len(b):return []
 a,b=a[:,None,:],b[None,:,:]
 A=cal[0]['C'];B=cal[1]['C'];w=A-B
 dot=lambda x,y:np.sum(x*y,axis=-1)
 D=dot(a,b); den=np.maximum(1-D*D,1e-8); da=dot(a,w); db=dot(b,w)
 k=(db*D-da)/den;l=(db-da*D)/den
 p=A+k[...,None]*a; q=B+l[...,None]*b
 X=(p+q)*.5;err=np.linalg.norm(p-q,axis=-1)
 valid=(X[...,0]>-.25)&(X[...,0]<10.25)&(X[...,1]>-.18)&(X[...,1]<20.2)&(X[...,2]>-.15)&(X[...,2]<7)&(k>7)&(l>7)&(err<.17)&(den>.001)
 rows=[]
 for u,v in np.argwhere(valid):
  rows.append([*X[u,v],err[u,v],u,v])
 return rows
candidates=[stereo(i) if 0<=i+off<n else [] for i in range(n)]
# Score evidence of local smooth line motion with enough speed to reject moving hands and static green objects.
def candidates_array(l,r):
 return [np.array(x).reshape(-1,6) for x in candidates[l:r]]
def select():
 A=candidates_array(0,n)
 best=[None]*n
 ls=np.ones((n,),dtype=int)
 for i in range(4,n-4):
  if not len(A[i]):continue
  C=A[i][:,:3]; S=np.zeros(len(C)); V=np.zeros(len(C))
  for g in [1,2,3,4]:
   P=A[i-g][:,:3]; Q=A[i+g][:,:3]
   if not len(P) or not len(Q):continue
   dp=np.linalg.norm(P[:,None,:]-C[None,:,:],axis=-1)
   pr,ce=np.where((dp>=.09*g)&(dp<1.38*g+.08))
   if not len(pr):continue
   guess=C[ce]*2-P[pr];guess[:,2]-=9.81*(g/25)**2
   dd=np.linalg.norm(guess[:,None,:]-Q[None,:,:],axis=-1)
   for jj in np.flatnonzero(np.min(dd,axis=1)<.115+.014*g):
    i0=ce[jj];err=np.min(dd[jj])/(.115+.014*g); S[i0]+=max(.2,1-err);V[i0]+=1
  if np.max(V)>0:
   score=S-A[i][:,3]*3
   score[V<1]=-999
   k=np.argmax(score)
   if score[k]>.24:best[i]=A[i][k].tolist()+[float(S[k]),int(V[k])]
 return best
best=select()
print('stereo raw',sum(bool(a) for a in candidates),'smooth candidates',sum(b is not None for b in best))
# player annotation clocks: use horizontal shirt centroids to match to spreadsheet foot x
w=openpyxl.load_workbook('../dataset-review/padelvic.xlsx',read_only=True,data_only=True)
pos={}
for row in list(w['Positions'].values)[1:]:
 try:pos[int(row[0])]=[float(row[k]) for k in range(1,17)]
 except (TypeError,ValueError):pass
for fps in [30,50,59.94]:
 err=[]
 for f,r in pos.items():
  i=round(f/fps*25)
  if i>=n: continue
  for k in range(2):
   x,_,area=d[0]['shirts'][i][k]
   if area>120:err.append(x-r[k*2]*1500/3626)
 print('XLSX vs footage',fps,len(err),round(float(np.median(np.abs(err))),2),round(float(np.quantile(np.abs(err),.75)),2))
# filtered rows are *candidates*, not independently validated truth. Preserve original pixel pairs for labeling.
rows=[]
for i,row in enumerate(best):
 if row is None:continue
 a,b=d[0]['ball'][i][int(row[4])],d[1]['ball'][i+off][int(row[5])]
 rows.append(dict(frame=i*2,t=i/25,xyz=[round(x,3) for x in row[:3]],sep=round(row[3],3),a=a[:2],b=b[:2],smooth=round(row[6],3),support=row[7]))
R=[dict(id=int(r[0]),startframe=int(r[1]),endframe=int(r[2])) for r in list(w['Plays'].values)[1:] if isinstance(r[1],(int,float)) and isinstance(r[2],(int,float))]
json.dump(dict(frames=n,offset_frames=off,offset_stats=offset_stats,positions=pos,rallies=R,stereo_candidates=sum(bool(a) for a in candidates),tracks=rows),open(f'real10/full/track-{limit}.json','w'),separators=(',',':'))
for r in R[:limit]:
 l,h=(r['startframe']+1)//2,r['endframe']//2
 print(r,'raw',sum(bool(a) for a in candidates[l:h+1]),'filtered',sum(x is not None for x in best[l:h+1]),'checks',[x for x in rows if 2*h-20<=x['frame']<=2*h+3][:4])
