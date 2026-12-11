from __future__ import annotations
import csv, hashlib, io, itertools, json, math, re, sys, zipfile
from pathlib import Path

archive, template, output = map(Path, sys.argv[1:4])
digest = hashlib.md5(archive.read_bytes()).hexdigest()
assert digest == "8f8e6ab3fd520c7bbeae9eff9b396265", digest
prefix = "2022_BCN_FinalF_1"
hp,bp,sp = (prefix+s for s in ("_homography.json","_ball.json","_shots.csv"))
base_root = re.compile(r"frame_(\d+)\.png",re.I)
def frame(fn):
    return int(base_root.fullmatch(fn)[1])
def iter_homography(stream):
    read=lambda:stream.read(1<<17)
    decoder=json.JSONDecoder()
    buf=read()
    assert '"homography"' in buf
    i=buf.index("[",buf.index('"homography"'))+1
    while True:
        if len(buf)-i < (1<<13):
            buf=buf[i:]+read()
            i=0
        while i<len(buf) and (buf[i].isspace() or buf[i]==","):
            i+=1
        if buf[i]=="]":return
        while True:
            try: obj,n=decoder.raw_decode(buf,i);break
            except json.JSONDecodeError:
                tail=read()
                if not tail:raise
                buf+=tail
        i=n
        yield obj

with zipfile.ZipFile(archive) as z:
    by_frame={}
    duplicate_rows=0
    with io.TextIOWrapper(z.open(hp),encoding="utf-8") as file:
        for obj in iter_homography(file):
            n=frame(obj["file_name"])
            xy=tuple((round((b-10)*100),round((a-5)*100)) for a,b in obj["location_m"].values() if math.isfinite(a) and math.isfinite(b))
            hash_h=tuple(round(x,6) for arr in obj["H"] for x in arr)
            if n in by_frame:
                duplicate_rows+=1
                if len(by_frame[n][0])>=len(xy):continue
            by_frame[n]=(xy,hash_h)

    b=json.load(z.open(bp))
    idx={x["id"]:frame(x["file_name"]) for x in b["images"]}
    cats={x["id"] for x in b["categories"] if x["name"].casefold()=="ball"}
    assert cats
    bxy={}
    for x in b["annotations"]:
        if x["category_id"] not in cats:continue
        X,Y,w,h=x["bbox"]
        if w>0 and h>0 and X>=0 and Y>=0:
            bxy[idx[x["image_id"]]]=(round(X+w/2,1),round(Y+h/2,1))
    w,h=b["images"][0]["width"],b["images"][0]["height"]
    shots={}
    with io.TextIOWrapper(z.open(sp),encoding="utf-8") as f:
        for row in csv.DictReader(f,delimiter=";"):
            if row["has_shot"]=="1":shots[frame(row["file_name"])]=row["category"].strip().casefold()
types=sorted(set(shots.values()))
codes={s:i+1 for i,s in enumerate(types)}
# Anonymous short-term tracks. Original annotation IDs are per-instance and are not identity data.
p4=list(itertools.permutations(range(4)))
prev=None
before=None
last_f=None
last_h=None
sequence=0
frames=[]
start,end=min(by_frame),max(by_frame)
for n in range(start,end+1):
    xy,H=by_frame.get(n,((),None))
    if len(xy)==4:
        reset=(prev is None or n != last_f+1 or H!=last_h)
        if not reset:
            guess=[p if not before else (p[0]+max(-20,min(20,p[0]-q[0])),p[1]+max(-20,min(20,p[1]-q[1]))) for p,q in zip(prev,before or prev)]
            dist=[[(a[0]-b[0])**2+(a[1]-b[1])**2 for b in xy] for a in guess]
            choice=min(p4,key=lambda ps:sum(dist[i][j] for i,j in enumerate(ps)))
            tracked=tuple(xy[j] for j in choice)
            shifts=[math.dist(a,b) for a,b in zip(prev,tracked)]
            reset=max(shifts)>140 or sum(d>65 for d in shifts)>=2
        if reset:
            tracked=tuple(sorted(xy,key=lambda p:(p[0]>0,p[1],p[0])))
            sequence+=1
            before=None
        else:before=prev
        prev=tracked
        last_f=n
        last_h=H
    else:
        tracked=tuple(sorted(xy,key=lambda p:(p[0]>0,p[1],p[0])))[:4]
        tracked=tracked+((None,None),)*(4-len(tracked))
        before=None;prev=None;last_f=None;last_h=None
        sequence+=1
    flat=[v for p in tracked for v in p]
    flat.extend(bxy.get(n,(None,None)))
    flat.extend((codes.get(shots.get(n),0),sequence))
    frames.append(flat)

D={"dataset":"PadelTracker100 v2","doi":"10.5281/zenodo.17020011","license":"CC BY 4.0","series":"Женский финал WPT Master Final 2022, Барселона","fps":30,"width":w,"height":h,"startFrame":start,
   "archiveDigest":"md5:"+digest,"sourcePaths":[hp,bp,sp],"ids":[1,2,3,4],"idKind":"anonymous locally associated tracks, reset on gaps, calibration changes or large jumps; not supported player identity",
   "shotTypes":types,"layout":["T1_x_cm","T1_y_cm","T2_x_cm","T2_y_cm","T3_x_cm","T3_y_cm","T4_x_cm","T4_y_cm","ball_x_broadcast_px","ball_y_broadcast_px","shot_code_1based_0_if_unannotated","track_segment_id"],"frames":frames}
assert len(frames)==end-start+1
assert len(by_frame)>40000 and sum(r[8] is not None for r in frames)>30000
assert len(types)>=5 and 10<sequence<len(frames)//3, (types,sequence)
source=template.read_text()
assert source.count("__REAL_DATA_PLACEHOLDER__")==1
output.write_text(source.replace("__REAL_DATA_PLACEHOLDER__",json.dumps(D,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("</","<\\/")))
print(json.dumps({"start":start,"end":end,"frames":len(frames),"duration_s":round((len(frames)-1)/30,3),"with_four_positions":sum(all(v is not None for v in r[:8]) for r in frames),"with_ball_2d":sum(r[8] is not None for r in frames),"shot_flag_frames":sum(r[10]!=0 for r in frames),"unique_homography":len(by_frame),"duplicate_rows":duplicate_rows,"continuity_segments":sequence,"size":output.stat().st_size,"source":D["series"]},ensure_ascii=False))
