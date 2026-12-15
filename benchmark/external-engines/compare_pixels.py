"""Fresh original Panasonic pixels, external unchanged fast detectors.
No reference positions passed to detectors; reference only graded afterward."""
import ast,sys,json,math,gzip,time,os
from pathlib import Path
from collections import Counter,deque
import numpy as np,cv2
root=Path(os.environ.get("SWOOSH_EXTERNAL_WORKSPACE",Path(__file__).resolve().parent)).resolve()
sys.path.insert(0,str(root/'padel_analyzer/backend/src'))
from cv.detectors.fast_ball import FastBallDetector
scope={'np':np,'cv2':cv2,'deque':deque}
tree=ast.parse((root/'PadelAnalyzer/main.py').read_text())
names={'seg_intersect','CourtCalibration','EventTimeline','EventDetector','BallDetector'}
nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(root/'PadelAnalyzer/main.py'),'exec'),scope)
cal=json.loads((root/'../mac-recalibration/joint-ab/joint_0.4.json').read_text())[0]
def project(p):
 x,_=cv2.projectPoints(np.array([p],float),np.array(cal['r']),np.array(cal['t']),np.array(cal['K']),np.array(cal['D']))
 return tuple(x[0,0].tolist())
corners=[project(p) for p in [[0,0,0],[10,0,0],[10,20,0],[0,20,0]]]
net=[project(p) for p in [[0,10,.92],[10,10,.92]]]
cv2.setNumThreads(2)
video=Path.home()/'Downloads/panasonic_final.mp4'
cap=cv2.VideoCapture(str(video));assert cap.isOpened()
assert abs(cap.get(cv2.CAP_PROP_FPS)-50)<.01
# All windows include warm-up before the targeted interval. No outcome labels
# enter processing. Nominated dev windows, not a held-out test.
wins=[(2,32,39),(12,191,198),(20,351,358),(52,1016,1023)]
players=[]
with gzip.open(root/'../mac-continuous-match/consensus.jsonl.gz','rt') as f:
 for l in f:players.append(json.loads(l))
import bisect
pt=[p['t'] for p in players]
reports=[]
for ident,s,e in wins:
 v=scope['BallDetector'](np.asarray(corners,np.float32));fast=FastBallDetector()
 tl=scope['EventTimeline']();ed=scope['EventDetector'](scope['CourtCalibration'](corners,*net),tl,{})
 rows=[];awards=[];last_event_count=0;unknown=0
 cap.set(cv2.CAP_PROP_POS_FRAMES,s*50)
 for i in range(s*50,e*50):
  ok,im=cap.read();assert ok
  t=i/50;im=cv2.resize(im,(1500,810))
  a=v.detect(im);bbox=fast.detect(im,i)
  b=None if bbox is None else [(bbox[0]+bbox[2])/2,(bbox[1]+bbox[3])/2]
  j=bisect.bisect_right(pt,t+1e-8)-1;pp=players[j] if j>=0 and t-pt[j]<=.65 else None
  pl={};team={}
  for k,q in enumerate(pp['players'] if pp else []):
   key=q.get('trackletId',k);x,y=q['xy'];pl[key]=project([x,y,.9]);team[key]=str(q['side']);ed.register(key)
  ed.player_names.update({k:str(k) for k in pl});ed.update(a,pl,team,t)
  for z in tl.events[last_event_count:]:
   side=z['team'] or team.get(z['pid'])
   if str(side) in ('-1','1'):awards.append({'t':z['ts'],'winnerSide':int(side)*(1 if z['kind']=='winner' else -1),'reason':z['kind']})
   else:unknown+=1
  last_event_count=len(tl.events)
  rows.append({'frame':i,'vlad':a,'analyzer_fast':b})
 reports.append({'id':ident,'start':s,'end':e,'frames':len(rows),'detections':{k:sum(r[k] is not None for r in rows) for k in ['vlad','analyzer_fast']},'awards':awards,'unknownSideEvents':unknown,'rows':rows})
 print(ident,reports[-1]['detections'],'awards',awards,flush=True)
cap.release()
# Grade only the original manual pixel marks within these windows.
ref={}
for x in ['real13/anchors.json','real15/anchors.json']:
 ref.update(json.loads((root/'../repo/research/padelvic-pilot'/x).read_text()))
for w in reports:
 if str(w['id']) not in ref:continue
 by={r['frame']:r for r in w['rows']};marks=[m for m in ref[str(w['id'])]['1'] if m[0] in by];counts={}
 for k in ['vlad','analyzer_fast']:
  c=Counter()
  for f,x,y in marks:
   p=by[f][k]
   c['missing' if p is None else 'correct' if math.dist(p,(x,y))<=15 else 'wrong']+=1
  counts[k]=dict(c)
 w['markCount']=len(marks);w['grade15px']=counts
 print('grade',w['id'],len(marks),counts,flush=True)
(root/'results/pixels.json').write_text(json.dumps({'windows':reports,'limitations':['Fresh Panasonic images resized to calibration pixel dimensions. Only default classical detectors, no YOLO fallback or TrackNet.','Player positions from existing external-camera archive, not external GUI tracking.','Nominated clips, historical manual pixel marks, 15px tolerance, not independent full reference.']},indent=2))
