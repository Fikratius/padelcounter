"""Research component A/B on identical PADELVIC source positions.
No external source code copied into SWOOSH. Not a complete video pipeline.
"""
import sys,types,gzip,json,math,collections,time,os
from pathlib import Path
import numpy as np
import cv2
root=Path(os.environ.get('SWOOSH_EXTERNAL_WORKSPACE',Path(__file__).resolve().parent)).resolve()
mht_control=os.environ.get('SWOOSH_MHT_CONTROL')=='1'
sys.path.insert(0,str(root/'padel_analyzer/backend/src'))
# Import the unchanged Padex event modules without its optional UI/video stack.
pkg=types.ModuleType('padex');pkg.__path__=[str(root/'Padex/src/padex')];sys.modules['padex']=pkg
from padex.schemas.tracking import BallFrame,Position3D,Position2D,BoundingBox,PlayerFrame
from padex.events.bounce import BounceDetector
from padex.events.shot import ShotDetector
from padex.events.point import PointSegmenter,PauseBasedBoundaryStrategy
from logic.event_detector import EventDetector
from logic.scoring_engine import PadelScoringEngine
from models.types import TeamId,ServerInfo
from models.config import EventDetectorConfig
from models.court_model import PadelCourtModel
from cv.court_calibration import CourtCalibration
# Load only unchanged computational classes of the Apache-licensed GUI
# script, without importing GUI / launching its UI or tracker downloads.
import ast
from collections import deque
scope={'np':np,'cv2':cv2,'deque':deque}
tree=ast.parse((root/'PadelAnalyzer/main.py').read_text())
names={'seg_intersect','CourtCalibration','EventTimeline','EventDetector','BallDetector'}
nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(root/'PadelAnalyzer/main.py'),'exec'),scope)
def rows(path):
 with gzip.open(path,'rt') as f:
  for line in f: yield json.loads(line)
def valid(p):
 return p and 0<=p['xyz'][0]<=10 and 0<=p['xyz'][1]<=20 and 0<=p['xyz'][2]<=7
players=list(rows(root/'../mac-continuous-match/consensus.jsonl.gz'))
source=[]
for r in rows(root/'../mac-terminal-recovery-v4-full/source-and-virtual.jsonl.gz'):
 p=(r['modes']['rate-aware'].get('source') or {}).get('p')
 if valid(p):source.append((r['frame'],r['t'],p))
print('source positions',len(source),flush=True)
cal=json.loads((root/'../mac-recalibration/joint-ab/joint_0.4.json').read_text())[0]
def project(p):
 x,_=cv2.projectPoints(np.array([p],float),np.array(cal['r']),np.array(cal['t']),np.array(cal['K']),np.array(cal['D']))
 return tuple(x[0,0].tolist())
corners=[project(p) for p in [[0,0,0],[10,0,0],[10,20,0],[0,20,0]]]
net=[project(p) for p in [[0,10,.92],[10,10,.92]]]
if mht_control:
 source=[]
 for r in rows(root/'../mac-global-rally-replay/match-history-frames.jsonl.gz'):
  if not r.get('selectedIds'):continue
  matches=[a for a in r.get('alternatives',[]) if a.get('trackId')==r.get('trackId') and set(a.get('observationIds',[]))==set(r['selectedIds'])]
  if len(matches)!=1:continue
  p=matches[0]
  if valid(p):source.append((r['frame'],r['t'],{'xyz':p['xyz'],'a':project(p['xyz'])}))
 print('older SWOOSH MHT-selected hypotheses',len(source),flush=True)

class Lookup:
 def __init__(self):self.current={}
 def get_player_id(self,k):return self.current.get(k)
def run_analyzer(first):
 look=Lookup()
 sc=PadelScoringEngine(golden_point=False,sets_to_win=2,first_server=ServerInfo(TeamId.TEAM_A if first==-1 else TeamId.TEAM_B,'P1' if first==-1 else 'P3'),team_players={TeamId.TEAM_A:['P1','P2'],TeamId.TEAM_B:['P3','P4']})
 ed=EventDetector(EventDetectorConfig(),CourtCalibration(),sc,look,{'P1':1,'P2':1,'P3':2,'P4':2},court_model=PadelCourtModel())
 j=-1;prev=None;ev=[];awards=[];current=0;original=sc.add_point
 def add(team,reason=None):
  before=len(sc.point_history)
  original(team,reason)
  if len(sc.point_history)>before:awards.append({'t':current,'winnerSide':-1 if team==1 else 1,'reason':reason.value if reason else None})
 sc.add_point=add
 for frame,t,p in source:
  current=t
  while j+1<len(players) and players[j+1]['t']<=t+1e-8:j+=1
  pp=players[j] if j>=0 and t-players[j]['t']<=.65 else None
  look.current={};pl=[]
  for k,q in enumerate(pp['players'] if pp else []):
   key=q.get('trackletId',k)
   look.current[key]='P1' if q['side']==-1 else 'P3'
   pl.append({'x':q['xy'][0],'y':q['xy'][1],'track_id':key})
  x,y,z=p['xyz'];speed=math.dist((x,y),prev[1][:2])/(t-prev[0])*3.6 if prev else 0
  b={'x':x,'y':y,'z':z,'speed':speed,'timestamp':t,'frame':frame,'detected':True}
  for e in ed.process(b,pl,frame):ev.append({'t':e.timestamp,'kind':e.event_type.value,'metadata':e.metadata})
  prev=t,p['xyz']
 return {'firstServerSideAssumption':first,'inputPositions':len(source),'events':ev,'awards':awards,'score':sc.get_score_display(),'tally':dict(collections.Counter(e['kind'] for e in ev))}
def run_padex():
 # The annotated intervals cover only the first 1052.22 seconds.
 # Keep this lane within that part of the archive; no manual point boundaries.
 b=[];pfs=[];j=-1
 for f,t,p in source:
  if t>1052.22:break
  b.append(BallFrame(frame_id=f,timestamp_ms=t*1000,position=Position3D(x=p['xyz'][0],y=p['xyz'][1],z=p['xyz'][2]),confidence=1))
  while j+1<len(players) and players[j+1]['t']<=t+1e-8:j+=1
  pp=players[j] if j>=0 and t-players[j]['t']<=.65 else None
  for k,q in enumerate(pp['players'] if pp else []):
   x,y=q['xy']
   if not (0<=x<=10 and 0<=y<=20):continue
   pfs.append(PlayerFrame(frame_id=f,timestamp_ms=t*1000,player_id=str(q.get('trackletId',k)),team_id=str(q['side']),bbox=BoundingBox(x1=0,y1=0,x2=0,y2=0),position=Position2D(x=x,y=y),confidence=1.0))
 bounce=BounceDetector().detect_bounces(b);shots=ShotDetector().detect_shots(pfs,b,bounce)
 bounds=PauseBasedBoundaryStrategy().find_boundaries(b,shots)
 points=[];error=None
 try:
  points=PointSegmenter().segment(shots,b)
 except Exception as e:error=str(e)
 awards=[{'t':q.shots[-1].timestamp_ms/1000,'winnerSide':int(q.winner_team_id),'reason':'last_shot_team','shots':len(q.shots)} for q in points if q.shots and q.winner_team_id in ['-1','1']]
 return {'inputPositions':len(b),'bounceCount':len(bounce),'bounceTypes':dict(collections.Counter(str(q.type.value) for q in bounce)),'shotCount':len(shots),'boundaryCount':len(bounds),'awards':awards,'segmentError':error}
def run_vlad():
 ca=scope['CourtCalibration'](corners,*net);timeline=scope['EventTimeline']()
 ed=scope['EventDetector'](ca,timeline,{})
 j=-1;processed=0;awards=[];last_event_count=0;unknown=0
 for f,t,p in source:
  if t>1052.22:break
  while j+1<len(players) and players[j+1]['t']<=t+1e-8:j+=1
  pp=players[j] if j>=0 and t-players[j]['t']<=.65 else None
  pl={};team={}
  for k,q in enumerate(pp['players'] if pp else []):
   key=q.get('trackletId',k);x,y=q['xy'];pl[key]=project([x,y,.9]);team[key]=str(q['side']);ed.register(key)
  ed.player_names.update({k:str(k) for k in pl})
  ed.update(tuple(p['a']),pl,team,t);processed+=1
  for e in timeline.events[last_event_count:]:
   ss=e['team'] or team.get(e['pid'])
   if str(ss) in ['-1','1']:
    side=int(ss);awards.append({'t':e['ts'],'winnerSide':side if e['kind']=='winner' else -side,'reason':e['kind']})
   else:unknown+=1
  last_event_count=len(timeline.events)
 return {'inputPositions':processed,'events':timeline.events,'awards':awards,'unknownSideEvents':unknown}
results={}
for name,fn in [('analyzer_near',lambda:run_analyzer(-1)),('analyzer_far',lambda:run_analyzer(1)),('padex',run_padex),('vlad',run_vlad)]:
 t=time.monotonic()
 try:results[name]=fn();results[name]['seconds']=time.monotonic()-t
 except Exception as e:results[name]={'error':repr(e)}
 print(name,{k:v for k,v in results[name].items() if k not in ['events','awards']},'awards',len(results[name].get('awards',[])),flush=True)
# References only loaded after inference. Fixed +/-1s association window.
ref=json.loads((root/'../repo/benchmark/source_vision/reference_inventory.json').read_text())
known=[q for q in ref['rows'] if q['outcome']]
for name,r in results.items():
 if 'awards' not in r:continue
 matches=[]
 for q in known:
  t=q['outcome']['terminalTime'];a=sorted([e for e in r['awards'] if abs(e['t']-t)<=1],key=lambda e:abs(e['t']-t))
  matches.append({'id':q['id'],'terminalTime':t,'historicalWinner':q['outcome']['winnerSide'],'nearest':a[0] if a else None,'match':bool(a and a[0]['winnerSide']==q['outcome']['winnerSide'])})
 r['historicalComparison']=matches
 print(name,'historical',sum(q['match'] for q in matches),'of',len(matches),'near time',sum(q['nearest'] is not None for q in matches),flush=True)
out={'results':results,'limitations':['External event components, not full external video pipelines. Same imperfect two-external-camera source archive; no virtual SWOOSH optics here.','Only conditional physical side, not verified team mapping; analyzer assumes initial server and fixed mapping, no independent full score.','Padex and Vlad processed first 1052.22s; analyzer full source stream. Missing frames not inserted; gaps handled by upstream code.','Historical 8 labels incomplete and one disputed; nearest within +/-1s not independently verified.']}
if mht_control:out['limitations']+=['Control uses older full-clock SWOOSH MHT hypotheses, not current V5 output. Vlad pixel positions are projections to the external Panasonic image plane, not actual observed pixels.']
(root/('results/mht-control.json' if mht_control else 'results/compare.json')).write_text(json.dumps(out,indent=2,default=str))
