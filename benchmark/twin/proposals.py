"""Causal ball candidates. This module needs only a video directory and clock."""
import argparse
from collections import deque
import json
import time
from pathlib import Path
import av
import cv2
import numpy as np

SIZE = 16
LIMIT = 6
DEADLINE = .20


def candidates(current, history):
    if not history:
        return
    old = history[0]
    delta = cv2.subtract(current, old)
    mask = cv2.bitwise_and(cv2.threshold(delta, 21, 255, cv2.THRESH_BINARY)[1],
                           cv2.inRange(current, 97, 255))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w*h < 2 or max(w,h)>96 or max(w,h)>min(w,h)*5:
            continue
        roi = np.s_[y:y+h, x:x+w]
        # Prioritize both small high-contrast balls and nearly circular blobs.
        peak = int(cv2.minMaxLoc(delta[roi])[1])
        area = cv2.countNonZero(mask[roi])
        ratio = min(w,h)/max(w,h)
        value = (peak + .5*cv2.minMaxLoc(current[roi])[1]) * (
            .55 + .3*ratio + .15*area/(w*h)) * min(1., .55+.12*area)
        boxes.append((value,x+(w-1)/2,y+(h-1)/2,max(w,h)))
    for _, u, v, extent in sorted(boxes,reverse=True)[:LIMIT]:
        d = max(14, round(2.4*extent))
        yield u, v, np.stack([cv2.resize(cv2.getRectSubPix(frame,(d,d),(u,v)),
                                        (SIZE,SIZE),interpolation=cv2.INTER_LINEAR)
                              for frame in (current, history[-1], old)])


def decode(root, cam, meta, times):
    if len(times)!=meta['count']:
        raise ValueError('clock length mismatch')
    with av.open(str(root/f'C{cam+1}.mp4')) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 1
        n = 0
        for i, frame in enumerate(video.decode(stream)):
            n += 1
            if (frame.pts is None or abs(frame.time-i/meta['fps'])>1e-5 or
                    (frame.width,frame.height)!=(meta['width'],meta['height']) or i>=len(times)):
                raise ValueError(f'frame or PTS mismatch, C{cam+1} {i}')
            t, ready, received = times[i]
            if not np.isfinite([t,ready]).all() or ready<t or abs(t-i/meta['fps'])>.49/meta['fps']:
                raise ValueError('invalid exposure or arrival')
            if not received or ready>i/meta['fps']+DEADLINE:
                yield i, None
                continue
            plane = frame.planes[0]
            if frame.format.name not in ('gray','yuv420p'):
                raise ValueError('expected 8-bit luma')
            data = np.frombuffer(plane,np.uint8).reshape(frame.height,plane.line_size)
            yield i, data[:,:frame.width].copy()
        if n!=meta['count']:
            raise ValueError('truncated video')


def extract(root, observer=None):
    root = Path(root)
    meta = json.loads((root/'video.json').read_text())
    clocks = json.loads((root/'clock.json').read_text())
    if len(clocks)!=4 or [c['name'] for c in meta['cameras']]!=['C1','C2','C3','C4']:
        raise ValueError('need C1 C2 C3 C4 in that order')
    coords, index, patches = [], [], []
    available = np.zeros(4*meta['count'], bool)
    for k in range(4):
        history = deque(maxlen=3)
        for i, frame in decode(root,k,meta,clocks[k]):
            if frame is None:
                history.clear()
                continue
            if observer is not None:
                observer.push(k,i,frame)
            available[i*4+k] = True
            for u, v, crop in candidates(frame,history):
                coords.append((u,v))
                index.append(4*i+k)
                patches.append(crop)
            history.append(frame)
        if meta['count']>=1000:
            print(root.name,f'C{k+1} decoded',meta['count'],'frames',flush=True)
    return dict(patches=np.asarray(patches,np.uint8).reshape(-1,3,SIZE,SIZE),
                index=np.asarray(index,np.int32), xy=np.asarray(coords,np.float32).reshape(-1,2),
                available=available)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('corpus',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--expect',type=int,default=0,help='follow a running render up to this many episodes')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    last = time.monotonic()
    while True:
        rows = (args.corpus/'index.jsonl').read_text().splitlines(True)
        rows = [r for r in rows if r.endswith('\n')]
        for line in rows:
            clip = json.loads(line)['id']
            out = args.out/(clip+'.npz')
            if out.exists():
                continue
            samples = extract(args.corpus/clip)
            np.savez(out.with_suffix('.tmp.npz'),**samples)
            out.with_suffix('.tmp.npz').replace(out)
            print(clip,'candidates',len(samples['index']),'frames',len(samples['available']),flush=True)
            last = time.monotonic()
        if len(rows)>=args.expect:
            break
        if time.monotonic()-last>300:
            raise TimeoutError('no newly rendered scenes for five minutes')
        time.sleep(2)


if __name__=='__main__':
    main()
