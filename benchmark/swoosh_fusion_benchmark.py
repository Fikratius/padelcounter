import json,csv,math,bisect,glob,sys
from pathlib import Path

def run(root,positions):
 root=Path(root); base=json.loads((root/'SWOOSH/research/padelvic-pilot/bulk/track.json').read_text())['tracks']; report=json.loads((root/'real24/run.json').read_text())
 tracks=[x for x in base if x['t']<357]
 for c in report['chunks'][1:]:
  p=root/'real24'/f"track-{c['start']*25}-{c['end']*25}.json"; tracks+=json.loads(p.read_text())['tracks']
 tracks=sorted({x['frame']:x for x in tracks}.values(),key=lambda x:x['t'])
 rows=list(csv.DictReader(open(positions,encoding='utf-8-sig'))); rows.sort(key=lambda r:float(r['time_s']))
 times=[float(r['time_s']) for r in rows]; bt=[x['t'] for x in tracks]
 def context(t,x,y,strict=False,retrospective=False):
  i=bisect.bisect_left(times,t); ix=range(max(0,i-50),min(len(rows),i+51)); ix=[k for k in ix if (not strict or rows[k]['source']!='interpolated') and (retrospective or times[k]<=t)]
  if not ix:return None
  k=min(ix,key=lambda k:abs(times[k]-t)); r=rows[k]
  if abs(times[k]-t)>(.5 if retrospective else .10):return None
  side=-1 if y<10 else 1; prefix='near' if side==-1 else 'far'; other='far' if side==-1 else 'near'
  def pos(n):return float(r[n+'_x_m']),float(r[n+'_y_m'])
  name=min([prefix+'1',prefix+'2'],key=lambda n:math.dist(pos(n),(x,y))); px,py=pos(name)
  if math.dist((px,py),(x,y))>1.8 or (py>3.5 if side==-1 else py<16.5):return None
  receivers=[pos(other+str(j)) for j in (1,2)]
  if not any((rx-5)*(px-5)<0 and (ry>14 if side==-1 else ry<6) for rx,ry in receivers):return None
  return dict(player=name,side=side,source=r['source'],positionTime=times[k],distance=round(math.dist((px,py),(x,y)),3))
 def candidates(mode):
  out=[]
  for i,a in enumerate(tracks):
   x,y,z=a['xyz']; side=-1 if y<10 else 1
   if not (0<=x<=10 and (0<=y<=3.3 or 16.7<=y<=20) and .15<=z<=1.25):continue
   if a['sep']>.18:continue
   ctx=context(a['t'],x,y,mode in ('strict','retro-strict'),mode.startswith('retro')) if mode!='ball' else None
   if mode!='ball' and not ctx:continue
   for j in range(i+1,min(i+35,len(tracks))):
    b=tracks[j]; dt=b['t']-a['t']
    if dt>.45:break
    if dt<.08 or b['sep']>.18:continue
    bx,by,bz=b['xyz']; dy=-side*(by-y); dx=bx-x
    if not (dy>=.65 and 4<=dy/dt<=32 and abs(dx)<=dy*1.6 and -.1<=bz<=2.5):continue
    if abs(dx)>.15 and dx*(5-x)<0:continue
    if out and a['t']-out[-1]['t']<1.5:break
    out.append(dict(t=a['t'],side=side,kind='serve_candidate',departure=b['t'],xyz=a['xyz'],context=ctx));break
  return out
 # Approximate manually reviewed attempts; not a complete reference, no precision.
 refs=[64,67,104,112]
 modes={m:candidates(m) for m in ['ball','fusion','strict','retro','retro-strict']}
 def summary(items):return {'candidates':len(items),'manualMatches':[{ 'reference':t,'candidate':min([v for v in items if abs(v['t']-t)<=1.5],key=lambda v:abs(v['t']-t),default=None)} for t in refs]}
 geometry=[]
 for r in rows:
  for side,prefix,other in [(-1,'near','far'),(1,'far','near')]:
   for j in (1,2):
    n=prefix+str(j); x,y=float(r[n+'_x_m']),float(r[n+'_y_m'])
    if not (0<=x<=10 and (0<=y<=3.3 if side==-1 else 16.7<=y<=20)):continue
    if any((float(r[other+str(k)+'_x_m'])-5)*(x-5)<0 and (float(r[other+str(k)+'_y_m'])>14 if side==-1 else float(r[other+str(k)+'_y_m'])<6) for k in (1,2)):
     geometry.append((float(r['time_s']),side,n,r['source']))
 geo_times=set(x[0] for x in geometry)
 return {'geometryCompatibleFrames':len(geo_times),'geometryObservedFrames':len(set(x[0] for x in geometry if x[3]!='interpolated')),'trackCount':len(tracks),'positions':len(rows),'referenceApproximate':refs,'referenceTolerance':1.5,'results':{m:summary(v) for m,v in modes.items()},'events':modes,'limitations':['offline candidate tracks, not raw SWOOSH camera observations','incomplete manual serve reference','player positions sparse; strict excludes interpolated rows','no verified legality or point awards']}
if __name__=='__main__':
 out=run(sys.argv[1],sys.argv[2]);Path(sys.argv[3]).write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='events'},indent=2))
