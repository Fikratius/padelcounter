import openpyxl, json, statistics, math, itertools as it, csv, zipfile
from pathlib import Path
from bisect import bisect_left
root=Path(__file__).parent
w=openpyxl.load_workbook(root/'../../dataset-review/padelvic.xlsx',read_only=True,data_only=True)
pos={}
for row in list(w['Positions'].values)[1:]:
 try:
  f=int(row[0]); a=list(map(float,row[1:17]))
  p=[a[k:k+2] for k in (8,10,12,14)]
  pos[f]=a
 except (TypeError,ValueError):pass
rs=json.loads((root/'../real10/results.json').read_text())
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
def packed(p,orig=False):
 # 1500x810 virtual calibration pixels scaled back to original Panasonic size
 return [q for x in p for q in (round(x[3]*3626/1500,2),round(x[4]*1960/810,2))]+[q for x in p for q in x[:2]]
out={}; compare=[]; totals={}; sample=[]
outcsv=root/'SWOOSH-PadelVic-координаты-игроков.csv'
with outcsv.open('w',encoding='utf-8-sig',newline='') as f:
 cw=csv.writer(f)
 cw.writerow(['rally_id','panasonic_frame','time_s','source','far1_x_m','far1_y_m','far2_x_m','far2_y_m','near1_x_m','near1_y_m','near2_x_m','near2_y_m'])
 for r in rs:
  rid=r['id']; p=root/f'zoom-{rid}.json'; found={}
  sources=[]
  for file in [p,root/f'tile-{rid}.json']:
   if file.exists():
    try: sources.append(json.loads(file.read_text())['raw'])
    except json.JSONDecodeError:pass
  raw=max(sources,key=lambda d:sum(candidates(c) is not None for c in d.values())) if sources else {}
  prev=None; pf=None
  for fr,c in raw.items():
   fr=int(fr);a=candidates(c)
   if not a:continue
   if fr in pos:
    ref=[pos[fr][k:k+2] for k in (8,10,12,14)];order=same(ref,a)
    compare.extend(d(x,y[:2]) for x,y in zip(ref,order))
   if prev is not None and fr-pf<=20:
    a=same(prev,a)
    if max(d(x[:2],y[:2]) for x,y in zip(prev,a))>(fr-pf)/50*7+.25:continue
   found[fr]=a;prev=a;pf=fr
  keys=sorted(found);counts={'author':0,'detected':0,'interpolated':0,'missing':0,'sample_frames':len(raw)}
  st,ed=r['startframe'],r['endframe']
  for fr in range(st,ed+1):
   if fr in pos:
    z=pos[fr]; flag='author'
   elif fr in found:
    z=packed(found[fr]);flag='detected'
   else:
    j=bisect_left(keys,fr)
    if j and j<len(keys) and keys[j]-keys[j-1]<=20:
     a,b=keys[j-1],keys[j]; p,q=found[a],found[b]
     if max(d(x[:2],y[:2]) for x,y in zip(p,q))>(b-a)/50*7+.25:
      counts['missing']+=1; continue
     l=(fr-a)/(b-a)
     z=packed([[round((1-l)*i+l*j,3) for i,j in zip(c,e)] for c,e in zip(p,q)]);flag='interpolated'
    else:
     counts['missing']+=1;continue
   out[fr]=z
   counts[flag]+=1
   cw.writerow([rid,fr,round(fr/50,2),flag,*[round(x,3) for x in z[8:]]])
  totals[rid]=counts
(root/'positions.json').write_text(json.dumps(out,separators=(',',':')))
(root/'coverage.json').write_text(json.dumps({'windows':totals,'reference_n':len(compare),'median_delta_m':statistics.median(compare) if compare else None,'p90_delta_m':sorted(compare)[int(.9*len(compare))] if compare else None},indent=2))
for k,v in totals.items():
 if k in [1,2,10,12,17,20,54]:print(k,v)
print(len(keys),len(out),len(compare),statistics.median(compare) if compare else None)
