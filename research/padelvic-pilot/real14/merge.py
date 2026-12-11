import openpyxl, json, statistics, math, itertools as it
from pathlib import Path
from bisect import bisect_left
root=Path(__file__).parent
d=math.dist
def candidates(frame):
 sel=[]
 for near in (False,True):
  a=sorted([p for p in frame if (p[1]<10)==near and p[2]>=.24],key=lambda p:-p[2])
  if len(a)<2 or (len(a)>2 and a[1][2]-a[2][2]<.19):return None
  if d(a[0][:2],a[1][:2])<.42:return None
  sel+=sorted(a[:2],key=lambda p:p[0])
 return sel
def same(prev,cur):
 cand=[cur[:2][::a]+cur[2:][::b] for a,b in it.product([1,-1],repeat=2)]
 return min(cand,key=lambda q:sum(d(x[:2],y[:2])**2 for x,y in zip(prev,q)))
def packed(p):
 return [q for x in p for q in (round(x[3]*3626/1500,2),round(x[4]*1960/810,2))]+[q for x in p for q in x[:2]]
out={};cnt={}
for p in root.glob('tile-*.json'):
 r=json.loads(p.read_text());rid=r['rally']; found={}
 prev=pf=None
 for fr,c in r['raw'].items():
  fr=int(fr);a=candidates(c)
  if not a:continue
  if prev is not None and fr-pf<=20:
   a=same(prev,a)
   if max(d(x[:2],y[:2]) for x,y in zip(prev,a))>(fr-pf)/50*7+.25:continue
  found[fr]=a;prev=a;pf=fr
 keys=sorted(found); cnt[rid]=0
 for fr in range(r['first'],r['last']+1):
  if fr in found:z=packed(found[fr])
  else:
   j=bisect_left(keys,fr)
   if not j or j>=len(keys) or keys[j]-keys[j-1]>20:continue
   a,b=keys[j-1],keys[j]; pp,qq=found[a],found[b]
   if max(d(x[:2],y[:2]) for x,y in zip(pp,qq))>(b-a)/50*7+.25:continue
   l=(fr-a)/(b-a);z=packed([[round((1-l)*i+l*j,3) for i,j in zip(c,e)] for c,e in zip(pp,qq)])
  out[fr]=z;cnt[rid]+=1
(root/'positions.json').write_text(json.dumps(out,separators=(',',':')))
print(cnt)
