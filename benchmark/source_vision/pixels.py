"""Continuous pixel candidates from the two original source cameras.
Not a trained detector. No labels or rally windows are consumed.
"""
import json,sys,math,time
from pathlib import Path
import cv2 as cv
import numpy as np
cv.setNumThreads(2)

def candidates(prev,img,nxt,cap=48):
    hsv=cv.cvtColor(img,cv.COLOR_BGR2HSV)
    value=hsv[:,:,2]
    def max_channel(d):
        x,y,z=cv.split(d);return cv.max(cv.max(x,y),z)
    d1=max_channel(cv.absdiff(img,prev))
    d2=max_channel(cv.absdiff(img,nxt))
    motion=cv.min(d1,d2)
    color=cv.inRange(hsv,(19,40,90),(95,255,255))
    # Local contrast permits a small, partly desaturated ball near white tape;
    # all proposals still require motion relative to both surrounding images.
    local=cv.morphologyEx(value,cv.MORPH_TOPHAT,cv.getStructuringElement(cv.MORPH_ELLIPSE,(9,9)))
    bright=cv.inRange(hsv,(0,0,155),(179,110,255))
    alt=cv.bitwise_and(bright,cv.inRange(local,20,255))
    mask=cv.bitwise_and(cv.bitwise_or(color,alt),cv.inRange(motion,10,255))
    H,W=mask.shape
    roi=np.zeros_like(mask)
    cv.fillConvexPoly(roi,np.int32([(int(.30*W),0),(int(.70*W),0),(W-1,H-1),(0,H-1)]),255)
    mask=cv.bitwise_and(mask,roi)
    rows=[]
    for cnt in cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv.boundingRect(cnt)
        if not (2<=w*h<=240 and max(w,h)<=24 and .22<=w/h<=4.5):continue
        yy,xx=np.where(mask[y:y+h,x:x+w]>0)
        if not len(xx):continue
        u=x+xx.mean();v=y+yy.mean();a=len(xx)
        c=float(np.mean(color[y+yy,x+xx]>0));m=float(np.mean(motion[y+yy,x+xx]))
        quality=.45*c+.35*min(1,m/55)+.20*min(1,a/9)
        rows.append((quality,[round(float(u),3),round(float(v),3),int(a)]))
    rows.sort(reverse=True,key=lambda x:x[0])
    # Round-robin image tiles: avoid large near-court blobs using all slots.
    tiles={}
    for q,p in rows:
        key=(int(p[0]/W*6),int(p[1]/H*4))
        tiles.setdefault(key,[]).append((q,p))
    selected=[]
    for i in range(cap):
        layer=sorted((v[i] for v in tiles.values() if len(v)>i),reverse=True,key=lambda x:x[0])
        if not layer:break
        selected.extend(p for _,p in layer[:cap-len(selected)])
        if len(selected)==cap:break
    return selected,len(rows)

def decode(path,height,limit=0):
    c=cv.VideoCapture(str(path))
    if not c.isOpened():raise ValueError('cannot decode '+str(path))
    fps=float(c.get(cv.CAP_PROP_FPS));w=int(c.get(cv.CAP_PROP_FRAME_WIDTH));h=int(c.get(cv.CAP_PROP_FRAME_HEIGHT))
    if not math.isfinite(fps) or fps<=0 or h<=0 or abs(w/h-1500/height)/(1500/height)>.025:
        c.release();raise ValueError('source aspect or clock incompatible with archived calibration')
    frames=[];times=[];window=[];n=0;total=0;start=time.perf_counter()
    try:
        while not limit or n<limit:
            ok,im=c.read()
            if not ok:break
            t=float(c.get(cv.CAP_PROP_POS_MSEC))/1000
            times.append(t)
            window.append(cv.resize(im,(1500,height),interpolation=cv.INTER_AREA))
            frames.append([])
            if len(window)==3:
                frames[n-1],raw=candidates(*window);total+=raw
                window.pop(0)
            n+=1
    finally:c.release()
    if not n:raise ValueError('empty source')
    valid_pts=all(math.isfinite(x) for x in times) and all(b>a for a,b in zip(times,times[1:]))
    if not valid_pts: times=[i/fps for i in range(n)]
    return dict(fps=fps,timestamps=times,ball=frames,decoded=n,source_size=[w,h],calibration_size=[1500,height],clock='decoder_pts' if valid_pts else 'nominal_fps_unverified',precap=total,retained=sum(map(len,frames)),processing_seconds=time.perf_counter()-start)
def main():
    a,b,out=sys.argv[1:4];limit=int(sys.argv[4]) if len(sys.argv)>4 else 0
    data={'panasonic':decode(a,810,limit),'gopro':decode(b,1000,limit),'limitations':['Classical color/contrast/motion proposals; not verified ball identity.','First and last frame intentionally have no three-frame evidence.','Source calibration and clock alignment require independent validation.']}
    Path(out).write_text(json.dumps(data,separators=(',',':')))
    print('PIXEL_SOURCE '+json.dumps({k:{q:v for q,v in x.items() if q not in ('ball','timestamps')} for k,x in data.items() if isinstance(x,dict)}),flush=True)
if __name__=='__main__':main()
