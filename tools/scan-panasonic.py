"""Sequential full-video candidate scan; not a trained ball detector or a point labeler."""
import argparse, cv2, json, math
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("video",type=Path)
p.add_argument("output",type=Path)
a=p.parse_args()
cap=cv2.VideoCapture(str(a.video))
if not cap.isOpened(): raise SystemExit("Cannot open original Panasonic MP4")
fps=cap.get(cv2.CAP_PROP_FPS)
expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if not math.isfinite(fps) or fps<=0: raise SystemExit("Invalid video fps")
a.output.parent.mkdir(parents=True,exist_ok=True)
tmp=a.output.with_suffix(a.output.suffix+".partial")
prev=None; n=0
with tmp.open("w") as out:
    while True:
        ok,frame=cap.read()
        if not ok: break
        h,w=frame.shape[:2]
        f=cv2.resize(frame,(1500,round(h*1500/w)))
        hsv=cv2.cvtColor(f,cv2.COLOR_BGR2HSV)
        gray=hsv[:,:,2].copy()
        mask=cv2.inRange(hsv,(25,46,130),(100,255,255))
        if prev is not None:
            mask=cv2.bitwise_and(mask,cv2.threshold(cv2.absdiff(gray,prev),10,255,cv2.THRESH_BINARY)[1])
        candidates=[]
        for cnt in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,bw,bh=cv2.boundingRect(cnt)
            if 3<=bw*bh<=135 and max(bw,bh)<=18:
                candidates.append({"u":(x+(bw-1)/2)*w/1500,"v":(y+(bh-1)/2)*h/f.shape[0],"area":bw*bh})
        out.write(json.dumps({"frame":n,"t":n/fps,"candidates":candidates},separators=(",",":"))+"\n")
        prev=gray;n+=1
cap.release()
if n==0 or (expected>0 and n!=expected): raise SystemExit(f"Incomplete decode: {n}/{expected}; partial output retained")
tmp.replace(a.output)
print(json.dumps({"decoded":n,"expected":expected,"fps":fps,"duration":n/fps,"note":"CFR approximation; validate timestamps against source PTS before reference alignment"}))
