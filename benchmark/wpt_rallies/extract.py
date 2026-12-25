"""Offline candidate extraction for fixed-view WPT Barcelona, no annotations or score input."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import time

import av
import cv2
import numpy as np

K = 12
R = 8
STEP = 5
BOX = (512, 256)
PATCH = (K, 2*R, 2*R, 5)
SMALL = (90,160,3)
KERNEL = np.ones((13,13), np.uint8)


def planes(frame):
    if (frame.width, frame.height, frame.format.name) != (1920,1080,'yuv420p'):
        raise ValueError('expected HD YUV420')
    result = []
    for i,p in enumerate(frame.planes):
        arr = np.frombuffer(p,np.uint8).reshape(-1,p.line_size)[:p.height,:p.width]
        if not i:
            arr = cv2.resize(arr,(960,540),interpolation=cv2.INTER_AREA)
        else:
            arr = arr.copy()
        arr[:BOX[1]//2,:BOX[0]//2] = 128
        result.append(arr)
    return result


def candidates(now,prev):
    y,u,v = now
    # A moving bright spot with less blue than its background. Local maxima
    # are proposals only. Never promote the strongest spot directly to a hit.
    dy = cv2.subtract(y,prev[0])
    du = cv2.subtract(prev[1],u)
    motion = cv2.addWeighted(dy,.65,du,.75,0)
    base = cv2.addWeighted(y,.38,u,-.48,36)
    score = cv2.addWeighted(base,1.,motion,.68,0)
    score = cv2.subtract(score,cv2.subtract(v,105))
    score = cv2.blur(score,(2,2))
    score[:R] = score[-R:] = 0
    score[:,:R] = score[:,-R:] = 0
    score[489:] = 0
    score[:130,:258] = 0
    # Dilation on a 2x subsample materially reduces CPU time.
    sm = cv2.resize(score,(480,270),interpolation=cv2.INTER_AREA)
    peaks = cv2.bitwise_and(sm,cv2.compare(sm,cv2.dilate(sm,KERNEL),cv2.CMP_EQ))
    cells = np.argpartition(peaks.ravel(),-K)[-K:]
    cells = cells[np.argsort(-peaks.ravel()[cells],kind='stable')]
    ys,xs = np.divmod(cells,480)
    ys = np.clip(ys*2+1,R,540-R)
    xs = np.clip(xs*2+1,R,960-R)
    return xs,ys


def extract(video,folder):
    cv2.setNumThreads(1)
    folder.mkdir(parents=True,exist_ok=False)
    t = time.monotonic()
    with av.open(str(video)) as f:
        stream, = f.streams.video
        if stream.average_rate != 30 or stream.start_time != 0 or stream.frames < 1:
            raise ValueError('expected constant rate 30 fps with known length')
        n = stream.frames
        stream.codec_context.thread_count = 2
        stream.codec_context.thread_type = 'AUTO'
        def array(name,shape,kind=np.uint8):
            return np.lib.format.open_memmap(folder/(name+'.npy'),mode='w+',shape=shape,dtype=kind)
        positions = array('positions',(n,K,2),np.int16)
        patches = array('patches',(n,*PATCH))
        thumbnails = array('mini',((n+STEP-1)//STEP,*SMALL))
        change = array('changes',(n,4),np.float32)
        history = deque(maxlen=3)
        delta = np.arange(-R,R)
        for i,frame in enumerate(f.decode(stream)):
            if frame.pts*frame.time_base*30 != i or frame.is_corrupt:
                raise ValueError('damaged or irregular stream')
            now = planes(frame)
            prev = history[-1] if history else now
            older = history[0] if history else now
            if i%STEP==0:
                thumbnails[i//STEP] = cv2.merge([cv2.resize(a,(160,90),interpolation=cv2.INTER_AREA)
                                                  for a in now])
            diff = cv2.absdiff(now[0],prev[0])
            # Only the field of play is used to detect a cut, never the overlay or the banners.
            for j,block in enumerate((diff[112:251,259:701],diff[250:460,188:772])):
                change[i,j] = cv2.countNonZero(cv2.threshold(block,32,255,cv2.THRESH_BINARY)[1])
                change[i,j+2] = cv2.sumElems(block)[0]
            xs,ys = candidates(now,older)
            positions[i,:,0],positions[i,:,1] = xs*2+1,ys*2+1
            yy = ys[:,None,None]+delta[None,:,None]
            xx = xs[:,None,None]+delta[None,None,:]
            patches[i] = np.stack([p[yy,xx] for p in (*now,*older[:2])],-1)
            history.append(now)
            if i%5000 == 0:
                print(video.name,i,round(time.monotonic()-t,1),flush=True)
        if i+1 != n:
            raise ValueError('short read')
    with video.open('rb') as f:
        sha = hashlib.file_digest(f,'sha256').hexdigest()
    (folder/'complete.json').write_text(json.dumps(dict(n=n,sha256=sha,mask=BOX,step=STEP))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    extract(a.video,a.out)
