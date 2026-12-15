"""External Apache event detector on the same original-camera selected pixels,
with and without the source stereo reconstruction mask. Research only."""
import ast,sys,json,math,gzip,time,bisect,os
from pathlib import Path
from collections import Counter,deque
import numpy as np,cv2
root=Path(os.environ['SWOOSH_EXTERNAL_WORKSPACE']).resolve()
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
def rows(p):
 with gzip.open(p,'rt') as f:
  for l in f:yield json.loads(l)
people=list(rows(root/'../mac-continuous-match/consensus.jsonl.gz'));pt=[p['t'] for p in people]
source={}
for r in rows(root/'../mac-terminal-recovery-v4-full/source-and-virtual.jsonl.gz'):
 if r['t']>1052.22:break
 p=(r['modes']['rate-aware'].get('source') or {}).get('p')
 if p:source[r['frame']]=p
modes=['mono','mono_stereo_mask','source_pixels']
contexts={}
for mode in modes:
 tl=scope['EventTimeline']();ed=scope['EventDetector'](scope['CourtCalibration'](corners,*net),tl,{})
 contexts[mode]={'tl':tl,'ed':ed,'awards':[],'last':0,'positions':0,'unknown':0}
avail=[];last=None;gaps=Counter();started=time.monotonic()
for r in rows(root/'../neural-49226794704/panasonic/panasonic-ball.jsonl.gz'):
 t=r['t'];fr=r['frame']
 if t>1052.22:break
 mono=r['ball'][0][:2] if len(r['ball'])==1 else None
 p=source.get(fr);actual=p['a'] if p else None
 if mono:
  if last is not None:
   dt=t-last;gaps['20ms' if dt<=.021 else '40–60ms' if dt<=.061 else '80–120ms' if dt<=.121 else '140–500ms' if dt<=.501 else '>500ms']+=1
  last=t
 avail.append({'t':t,'mono':bool(mono),'source':bool(p),'same':bool(mono and actual and math.dist(mono,actual)<=2)})
 j=bisect.bisect_right(pt,t+1e-8)-1;pp=people[j] if j>=0 and t-pt[j]<=.65 else None
 pl={};team={}
 for k,q in enumerate(pp['players'] if pp else []):
  key=q.get('trackletId',k);x,y=q['xy'];pl[key]=project([x,y,.9]);team[key]=str(q['side'])
 for mode,c in contexts.items():
  b=mono if mode=='mono' else mono if mode=='mono_stereo_mask' and p else actual if mode=='source_pixels' else None
  # The same observation-only clock for all lanes: don't add None frames
  # to one lane only. This matches the earlier archive comparator.
  if b is None:continue
  ed=c['ed'];tl=c['tl'];c['positions']+=1
  for k in pl:ed.register(k)
  ed.player_names.update({k:str(k) for k in pl})
  ed.update(tuple(b),pl,team,t)
  for e in tl.events[c['last']:]:
   ss=e['team'] or team.get(e['pid'])
   if str(ss) in ['-1','1']:
    c['awards'].append({'t':e['ts'],'winnerSide':int(ss)*(1 if e['kind']=='winner' else -1),'reason':e['kind']})
   else:c['unknown']+=1
  c['last']=len(tl.events)
out={'sourcePositions':len(source),'monoGaps':dict(gaps),'results':{},'seconds':time.monotonic()-started}
ref=json.loads((root/'../repo/benchmark/source_vision/reference_inventory.json').read_text())['rows']
for mode,c in contexts.items():
 matches=[]
 for q in ref:
  if not q['outcome']:continue
  t=q['outcome']['terminalTime'];a=sorted([e for e in c['awards'] if abs(e['t']-t)<=1],key=lambda e:abs(e['t']-t))
  window=[r for r in avail if abs(r['t']-t)<=.75]
  matches.append({'id':q['id'],'t':t,'historicalWinner':q['outcome']['winnerSide'],'monoFrames':sum(r['mono'] for r in window),'sourceFrames':sum(r['source'] for r in window),'samePixels':sum(r['same'] for r in window),'nearest':a[0] if a else None,'match':bool(a and a[0]['winnerSide']==q['outcome']['winnerSide'])})
 out['results'][mode]={'positions':c['positions'],'awards':c['awards'],'unknown':c['unknown'],'matches':matches}
 print(mode,c['positions'],len(c['awards']),sum(q['match'] for q in matches),'of',len(matches),[(q['id'],q['monoFrames'],q['sourceFrames'],q['match']) for q in matches],flush=True)
out['limitations']=['Same external 2D heuristic, same player context, input masks differ. Original Panasonic pixels, not SWOOSH camera images.','Input track identities and source stereo hypotheses are not verified; earlier source may choose a different raw pixel.','Historical 8 labels incomplete, nearest time +/-1s and physical side only; no match score.']
Path(sys.argv[1]).write_text(json.dumps(out,indent=2))
