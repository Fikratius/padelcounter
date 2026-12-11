import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import cv2 as c,numpy as np,json,sys
from pathlib import Path
p=Path('real14')
if len(sys.argv)>1:cases=[json.loads((p/f'clip-{i}.json').read_text()) for i in sys.argv[1:]]
else:cases=[json.loads(a.read_text()) for a in sorted(p.glob('clip-*.json'))]
for r in cases:
 i=r['id']; clips=[]
 for cam in (1,2):
  d=p/f'clip-{i}-cam{cam}'
  keys=sorted(int(x.stem) for x in d.glob('*.jpg'))
  if not keys:continue
  # The motion marker is approximate; show the approach and the after-play.
  times=[r['marker']+d for d in (-1.6,-1.3,-1,-.75,-.5,-.32,-.16,0,.16,.32,.5,.75)]
  seq=[]
  for t in times:
   k=min(keys,key=lambda x:abs(x/25-t)); f=c.imread(str(d/f'{k}.jpg'))
   if f is None:continue
   f=c.resize(f,(440,round(f.shape[0]*440/1500)))
   c.putText(f,f'{i} / {cam}  {k/25:.2f}',(9,24),c.FONT_HERSHEY_SIMPLEX,.65,(30,235,255),2)
   seq.append(f)
  for z in range(0,len(seq),4):
   a=seq[z:z+4]
   while len(a)<4:a.append(np.zeros_like(a[0]))
   clips.append(np.hstack(a))
 if clips:c.imwrite(str(p/f'story-{i}.jpg'),np.vstack(clips))
