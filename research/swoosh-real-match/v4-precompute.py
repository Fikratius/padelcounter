from __future__ import annotations
import io,json,math,re,statistics,subprocess,sys,zipfile
from pathlib import Path
w=Path("swoosh-real-match")
v3=(w/"SWOOSH-real-match-v3.html").read_text()
v3data=json.JSONDecoder().raw_decode(v3,v3.index("const realData = ")+len("const realData = "))[0]
helper=(w/"embed_padeltracker.py").read_text()
ns={"json":json}
exec(helper[helper.index("def iter_homography"):helper.index("with zipfile.ZipFile")],ns)
with zipfile.ZipFile("real-source-reference/pt100.zip") as z, io.TextIOWrapper(z.open(v3data["sourcePaths"][0]),encoding="utf-8") as file:
    Hs={}
    for obj in ns["iter_homography"](file):
        f=int(re.search(r"\d+",obj["file_name"])[0])
        if f not in Hs: Hs[f]=obj["H"]
def xy(h,px,py):
    a,b,c=h[0]; d,e,f=h[1]; g,j,k=h[2]
    W=g*px+j*py+k
    if abs(W)<1e-9:return None
    return ((d*px+e*py+f)/W-10,(a*px+b*py+c)/W-5,W)
probes=[]
for h in Hs.values():
    a=xy(h,960,500);b=xy(h,960,800)
    if a and b and a[2]*b[2]>0 and abs(b[0]-a[0])>1:
        probes.append(b[0]-a[0])
assert probes
near_sign=1 if statistics.median(probes)>0 else -1
assert sum(x*near_sign>0 for x in probes)/len(probes)>.99
rays=[]
for i,row in enumerate(v3data["frames"]):
    f=i+v3data["startFrame"];h=Hs.get(f)
    if h is None or row[8] is None or row[9] is None:rays.append(None);continue
    q=xy(h,row[8],row[9]);g=xy(h,960,800)
    if not q or not g or g[2]*q[2]<=0 or not all(math.isfinite(x) for x in q):rays.append(None);continue
    rays.append([round(q[0]*100),round(q[1]*100)])
data_json=lambda x:json.dumps(x,ensure_ascii=False,separators=(",",":"),allow_nan=False)
g=(w/"v4-geometry.js").read_text().replace("__NEAR_SIGN__",str(near_sign)).replace("__RAYS_CM__",data_json(rays))
(w/"v4-geometry-final.js").write_text(g)
js=re.search(r"<script>([\s\S]+?)</script>",v3).group(1).split("const el=id=>")[0]
js+="\n"+g+"\nconst data="+data_json(v3data)+";\nconsole.log(JSON.stringify({mesh:scanGeometry(data,'mesh'),face:scanGeometry(data,'face')}));\n"
out=subprocess.run(["node","-"],input=js,encoding="utf-8",check=True,capture_output=True)
stats=json.loads(out.stdout)
stats["orientationEvidence"]={"sign":near_sign,"probeRows":len(probes),"medianLongitudinalDifferenceMeters":round(statistics.median(probes),3),"source":"Source image y=800 vs y=500 at x=960, projected by per-frame supplied H. Positive longitudinal shift toward bottom of image implies camera behind positive-x back glass."}
(w/"v4-coverage.json").write_text(data_json(stats))
print(data_json(stats))
