"""Causal formation estimates from the near-horizon silhouettes in four fixed views."""
import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import cv2
import numpy as np
from .proposals import decode


def floor_at(cam,u,v,w,h):
    """Undistort image coordinates, intersect the calibrated ray with z=0."""
    x,y = (u-w*.5)/cam['fx'], (h*.5-v)/cam['fy']
    a,b = x,y
    for _ in range(8):
        scale = 1+cam['k1']*min(a*a+b*b,6.)
        a,b = x/scale,y/scale
    ray = np.array(cam['f'])+a*np.array(cam['r'])+b*np.array(cam['up'])
    if ray[2]>=-.03:
        return None
    o = np.array(cam['o'])
    xy = (o-o[2]*ray/ray[2])[:2]
    if not (.05<xy[0]<9.95 and .05<xy[1]<19.95 and cam['side']*(xy[1]-10)>.65):
        return None
    return xy


def silhouettes(frame,bg,cam,w,h):
    # Work in the central horizontal band of a half-resolution image.
    horizon = 124
    delta = cv2.absdiff(frame,bg)
    foreground = cv2.inRange(delta,15,255)
    raw = cv2.medianBlur(foreground,3)
    mask = cv2.morphologyEx(raw,cv2.MORPH_CLOSE,np.ones((9,4),np.uint8))
    regions = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in regions:
        x,y,b,d = cv2.boundingRect(contour)
        if b<5 or b>160 or y>=horizon-10 or y+d<horizon+11 or d<27 or b>d*1.35:
            continue
        yy,xx = np.nonzero(raw[y:y+d,x:x+b])
        if len(yy)<75:
            continue
        # The bottom percentile rejects thin shadows. If the feet are in
        # the net mask, use an approximate human height to reject bad blobs.
        foot = float(np.quantile(yy,.98))+y
        head = float(np.quantile(yy,.02))+y
        below,above = foot-horizon,horizon-head
        if below<10 or above<10 or not .36<below/above<1.6:
            continue
        mid = float(np.median(xx))+x
        if mid<3 or mid>637:
            continue
        # Use the visible soles for range, not a stereo match of two players.
        uv = mid*w/640,(foot+200-horizon+1)*h/400
        xy = floor_at(cam,*uv,w,h)
        if xy is None:
            continue
        density = len(xx)/(d*b)
        quality = min(1.,density/.35)*min(1.,len(xx)/320)*min(1.,mid/60,(640-mid)/60)
        quality *= np.exp(-abs(np.log(below/above/.75)))
        if quality>.18:
            yield quality,xy


def merge(proposals):
    keep = []
    for score,xy in sorted(proposals,key=lambda x:-x[0]):
        if any(np.linalg.norm(xy-p)<.95 for p in keep):
            continue
        keep.append(xy)
        if len(keep)==2:
            break
    return [p.round(3).tolist() for p in keep]


class Formation:
    def __init__(self,meta):
        self.meta = meta
        self.step = meta['fps']//5
        self.output = defaultdict(list)
        self.history = [deque(maxlen=23) for _ in range(4)]
        self.bg = [None]*4

    def push(self,k,i,frame):
        if i%self.step:
            return
        meta = self.meta
        cam = meta['cameras'][k]
        history = self.history[k]
        band = cv2.resize(frame,(640,400),interpolation=cv2.INTER_AREA)[76:324]
        # Normalize common-mode illumination changes. Only older images
        # enter the background, updated at 1 Hz to keep CPU cost low.
        norm = cv2.convertScaleAbs(band,alpha=90/max(30,cv2.mean(band)[0]))
        if len(history)>=5 and (self.bg[k] is None or i%meta['fps']==0):
            stack = np.stack(history,axis=-1)
            m = len(history)//2
            stack.partition(m,axis=-1)
            self.bg[k] = stack[:,:,m].copy()
        if self.bg[k] is not None:
            self.output[i,cam['side']].extend(silhouettes(norm,self.bg[k],cam,meta['width'],meta['height']))
        if not history or i%meta['fps']==0:
            history.append(norm)

    def rows(self):
        return [[i,merge(self.output[i,-1])+merge(self.output[i,1])]
                for i in range(0,self.meta['count'],self.step)]


def estimate(root):
    root = Path(root)
    meta = json.loads((root/'video.json').read_text())
    clocks = json.loads((root/'clock.json').read_text())
    observer = Formation(meta)
    for k in range(4):
        for i,frame in decode(root,k,meta,clocks[k]):
            if frame is not None:
                observer.push(k,i,frame)
    return observer.rows()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rows = estimate(args.episode)
    args.out.write_text(json.dumps(rows,allow_nan=False)+'\n')
    print('observations',len(rows),'with four players',sum(len(p)==4 for i,p in rows))
