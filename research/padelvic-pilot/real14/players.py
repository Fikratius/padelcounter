import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,subprocess as sp, numpy as np, cv2 as cv, onnxruntime as ort, itertools as it
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
cv.setNumThreads(1)
root=Path(__file__).parent
K,R,D,C=[np.array(json.loads((root/'../calibration.json').read_text())[0][k]) for k in ['K','R','D','C']]
opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
net=ort.InferenceSession(str(root/'../real12/pose.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
inp=net.get_inputs()[0].name
S=1280;H=692
def infer(f):
 im=np.full((640,640,3),114,dtype=np.uint8)
 zones=[(135,180,1145,676,4,0,True),(320,105,960,373,360,0,False)]
 zones2=[]
 for x0,y0,x1,y1,yp,xp,target in zones:
  crop=f[y0:y1,x0:x1,:]; ratio=640/(x1-x0); h=round((y1-y0)*ratio)
  im[yp:yp+h]=cv.resize(crop,(640,h))[:,:,::-1]
  zones2.append((x0,y0,yp,yp+h,ratio,target))
 pred=net.run(None,{inp:np.ascontiguousarray(im.transpose(2,0,1)[None],dtype=np.float32)/255})[0][0].T
 if pred.shape[1]!=56:raise ValueError(pred.shape)
 pred=pred[pred[:,4]>.13]
 if not len(pred): return []
 box=pred[:,:4].copy();box[:,:2]-=box[:,2:]*.5
 keep=cv.dnn.NMSBoxes(box.tolist(),pred[:,4].tolist(),.13,.45)
 out=[]
 for j in np.asarray(keep).reshape(-1):
  x,y,ww,hh,conf=pred[j,:5]; zone=next((z for z in zones2 if z[2]<=y<z[3]),None)
  if zone is None:continue
  x0,y0,yp,ymax,ratio,target=zone
  u,v=map(float,(x,y+.5*hh));k=pred[j,5:].reshape(17,3); ankles=k[15:17][k[15:17,2]>.5]
  if len(ankles):u=.6*u+.4*np.mean(ankles[:,0]);v=max(v-2,float(max(ankles[:,1])+2))
  pix=np.array([(u/ratio+x0)*1500/S,((v-yp)/ratio+y0)*810/H])
  norm=cv.undistortPoints(pix.reshape(1,1,2),K,D).reshape(2)
  ray=R.T@[*norm,1]; xyz=C-ray*C[2]/ray[2]
  if .02<xyz[0]<9.98 and .04<xyz[1]<19.96 and abs(xyz[1]-10)>.10 and (xyz[1]<10)==target and hh>16:
   out.append([round(float(xyz[0]),3),round(float(xyz[1]),3),round(float(conf),3),*(round(float(v),1) for v in pix)])
 return out
def process(r):
 start,end=r['startframe'],r['endframe']
 step=10
 # first output frame exactly at start, select every tenth source frame
 cmd=['ffmpeg','-nostdin','-v','error','-threads','3','-ss',str(start/50),'-i',str(root/'head1'),'-t',str((end-start+1)/50),'-an','-filter_threads','1','-vf',f"select='not(mod(n,{step}))',scale={S}:{H}",'-fps_mode','passthrough','-pix_fmt','bgr24','-f','rawvideo','-threads','1','pipe:1']
 q=sp.Popen(cmd,stdout=sp.PIPE)
 data={}
 for f in range(start,end+1,step):
  b=q.stdout.read(S*H*3)
  if len(b)!=S*H*3:break
  data[f]=infer(np.frombuffer(b,dtype=np.uint8).reshape(H,S,3))
 q.stdout.close();code=q.wait()
 output={'rally':r['id'],'first':start,'last':end,'step':step,'raw':data}
 p=root/f"tile-{r['id']}.json"
 p.write_text(json.dumps(output,separators=(',',':')))
 print(r['id'],len(data),sum(sum(p[1]<10 for p in v)>=2 and sum(p[1]>10 for p in v)>=2 for v in data.values()),code,flush=True)
rs=[]
for f in ('dev-frozen.json','hold-frozen.json'):
 f=root/f
 if f.exists():
  for r in json.loads(f.read_text()):rs.append({**r,'startframe':round(r['start']*50),'endframe':round(r['end']*50)})
todo=[r for r in rs if not (root/f'tile-{r["id"]}.json').exists()]
with ThreadPoolExecutor(int(os.environ.get('JOBS',3))) as pool:list(pool.map(process,todo))
