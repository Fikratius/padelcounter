import json, math, sys, time
from pathlib import Path
from collections import Counter

def audit(root):
 root=Path(root); anchors=json.loads((root/'real13/anchors.json').read_text()); rows=[]
 for rid, cams in anchors.items():
  stereo=json.loads((root/f'real13/stereo-{rid}.json').read_text())['obs']
  for cam,marks in cams.items():
   raw=json.loads((root/f'real13/cand-{rid}-{cam}.json').read_text()); raw={int(k):v for k,v in raw.items()}
   # Use original frame IDs. No manual mark is used to select predictions.
   paired={}
   for cs in stereo.values():
    for c in cs: paired.setdefault(c['frame' if cam=='1' else 'gopro_frame'],[]).append(c['a' if cam=='1' else 'b'])
   valid={k:[p for p in v if len(p)>=3 and all(math.isfinite(x) for x in p[:3])] for k,v in raw.items()}
   # Local motion coherence: two-sided constant-velocity support, no reference input.
   pred={}; start=time.perf_counter()
   for k,cs in valid.items():
    scores=[]
    for p in cs:
     support=0.; count=0
     for g in (1,2,3):
      left=valid.get(k-g,[]);right=valid.get(k+g,[]);best=0.
      for a in left:
       speed=math.dist(a[:2],p[:2])/g
       if not .6<=speed<=45: continue
       q=(2*p[0]-a[0],2*p[1]-a[1]);lim=4+2*g
       for b in right:
        err=math.dist(q,b[:2])
        if err<lim: best=max(best,1-err/lim)
      if best>0: count+=1;support+=best
     if count>=2: scores.append((support,p[:2]))
    scores.sort(reverse=True)
    if scores and not any(scores[0][0]-s<.25 and math.dist(scores[0][1],q)>8 for s,q in scores[1:]): pred[k]=scores[0][1]
   elapsed=time.perf_counter()-start
   for f,x,y in marks:
    def dist(cs): return min((math.dist((x,y),p[:2]) for p in cs),default=None)
    rawcs=valid.get(f,[]); best=max(rawcs,key=lambda p:p[2]) if rawcs else None
    rows.append(dict(clip=int(rid),camera=int(cam),frame=f,raw_frame_present=f in valid,raw_nearest=dist(rawcs),stereo_nearest=dist(paired.get(f,[])),largest_blob=dist([best] if best else []),motion=dist([pred[f]] if f in pred else [])))
   print(rid,cam,'frames',len(raw),'motion_output',len(pred),'seconds',round(elapsed,3),file=sys.stderr)
 return rows

def summarize(rows):
 out={}
 for key,rs in [('all',rows)]+[(str(k),[r for r in rows if r['clip']==k]) for k in sorted({r['clip'] for r in rows})]:
  out[key]={'marks':len(rs),'raw_frame_present':sum(r['raw_frame_present'] for r in rs)}
  for col in ['raw_nearest','stereo_nearest','largest_blob','motion']:
   out[key][col]={'output':sum(r[col] is not None for r in rs),**{str(t):sum(r[col] is not None and r[col]<=t for r in rs) for t in (5,10,15)}}
 return out
if __name__=='__main__':
 rows=audit(sys.argv[1]);result={'summary':summarize(rows),'rows':rows,'limitations':['Development manual anchors from same four clips; not independent test.','Raw and stereo nearest are oracle candidate availability, not detector accuracy.','Absent raw frames count as misses; anchors only used after prediction.','Motion predictor offline with up to 3 future frames; not image inference.']};Path(sys.argv[2]).write_text(json.dumps(result,indent=2));print(json.dumps(result['summary'],indent=2))
