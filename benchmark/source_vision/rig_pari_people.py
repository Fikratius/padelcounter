"""Reconstruct anonymous player foot positions from fixed Pari end-court clips.

Scene construction only. Inputs are the recording, its start time in the match
and a local YOLO pose model. No point times, audio, score or team identifiers.
"""
import argparse
import json
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np


def frames(path, start, stride, end=None, *, plai=False):
    if plai:
        if __package__:
            from .plai_visual import hide
        else:
            from plai_visual import hide
    with av.open(str(path)) as clip:
        stream = clip.streams.video[0]
        stream.codec_context.thread_count = 2
        stream.codec_context.thread_type = 'AUTO'
        if end is not None:
            clip.seek(int(start/stream.time_base),stream=stream)
        i = -1
        for frame in clip.decode(stream):
            if end is not None:
                if frame.time < start:
                    continue
                if frame.time >= end:
                    break
            i += 1
            if i % stride:
                continue
            image = frame.to_ndarray(format='bgr24')
            h, w = image.shape[:2]
            if abs(w/h - 16/9) > .01:
                raise ValueError('only the 16:9 end-court preset is supported')
            if plai:
                hide(image)
            else:
                image[:math.ceil(.235*h), :math.ceil(.301*w)] = 0
            if (h,w) != (540,960):
                image = cv2.resize(image,(960,540))
            yield round((start if end is None else 0) + frame.time, 3), image


def detect(video, start, model, stride=6, far=False, samples=None):
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    net = YOLO(str(model))
    items = []
    then = time.monotonic()
    for t, image in frames(video,start,stride) if samples is None else samples:
        crop = image[:224,240:688] if far else image
        result = net.predict(crop, conf=.11 if far else .15, classes=[0],
                             imgsz=640 if far else 800, device='cpu',
                             verbose=False, max_det=12)[0]
        detections = []
        for box, pose in zip(result.boxes.data.cpu().numpy(),result.keypoints.data.cpu().numpy()):
            if far:
                box, pose = box.copy(), pose.copy()
                box[[0,2]] += 240
                pose[:,0] += 240
            detections.append([np.round(box[:5].astype(float),3).tolist(),
                               np.round(pose[15:17].astype(float),3).tolist()])
        items.append([t,detections])
        if len(items) == 1 or len(items) % 80 == 0:
            print(video.name,len(items),round(time.monotonic()-then,2),flush=True)
    return items


def ground(pixel, height, calibration):
    """Unproject one pixel at estimated foot or ankle height."""
    camera = np.asarray(calibration['C'])
    rotation = np.asarray(calibration['R'])
    distorted = (np.asarray(pixel)-calibration['c'])/calibration['f']
    uv = distorted
    for _ in range(12):
        r2 = uv @ uv
        uv = distorted / (1 + calibration['k1']*r2 + calibration['k2']*r2*r2)
    ray = uv @ rotation[:2] + rotation[2]
    return camera[:2] + (height-camera[2])*ray[:2]/ray[2]


def person(box, ankles, calibration, far):
    x0,y0,x1,y1,confidence = box
    if y1 >= (222 if far else 538) or y1 < 60 or x1-x0 < 6 or y1-y0 < 20:
        return None
    if far and (x0 <= 241 or x1 >= 687):
        return None
    if x0 <= 1 or x1 >= 959:
        return None
    feet = [ground((x,y),.11,calibration) for x,y,q in ankles
            if q >= .5 and x0-3 < x < x1+3 and y0+.48*(y1-y0) < y <= y1+3]
    base = ground(((x0+x1)/2,y1),0,calibration)
    if feet:
        # Downweight the box midpoint when a player's legs are spread wide.
        center = np.mean(feet,axis=0)
        weight = .72 if len(feet)==2 else .48
        base = center*weight + base*(1-weight)
    elif confidence < .3:
        return None
    if not (-.15 <= base[0] <= 10.15 and -.25 <= base[1] <= 20.25):
        return None
    base = np.clip(base,[0,0],[10,20])
    return confidence + .1*len(feet), base


def far_silhouettes(video, start, stride, images=None):
    """Conservative connected components when the small far players escape pose detection.

    The background median is for offline reconstruction only. The rig never sees
    these images. Restrict to raised components with a plausible foot location.
    """
    stream = frames(video,start,stride) if images is None else images
    samples = [(t,im[:163,280:638].copy()) for t,im in stream]
    if not samples:
        raise ValueError('empty video')
    background = np.median([im for t,im in samples[::max(1,len(samples)//65)]],axis=0).astype(np.uint8)
    rows = []
    for t,im in samples:
        mask = np.uint8(np.max(cv2.absdiff(background,im),axis=2)>28)*255
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((9,3),np.uint8))
        silhouettes = []
        for contour in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]:
            x,y,w,h = cv2.boundingRect(contour)
            if not (x>0 and x+w<358 and 14<=y<=96 and 9<=w<=47 and
                    29<=h<=89 and .13<w/h<.91 and 59<y+h<153):
                continue
            area = cv2.contourArea(contour)
            if area < max(150,w*h*.23):
                continue
            ys,xs = np.nonzero(mask[y:y+h,x:x+w])
            shoe = xs[ys>h*.79]
            if len(shoe)<4:
                continue
            shoes_x = .65*np.mean(shoe)+.35*np.mean(xs)+x+280
            silhouettes.append([round(float(shoes_x),2),y+h,w,h,round(float(area),1)])
        rows.append([t,silhouettes])
    return rows


def combine(full, crop, calibration, silhouettes=None):
    if [t for t,_ in full] != [t for t,_ in crop]:
        raise ValueError('incompatible capture clocks')
    output = []
    if silhouettes is not None and [t for t,_ in full] != [t for t,_ in silhouettes]:
        raise ValueError('incompatible silhouette clock')
    for i,((t,bodies),(_,far_bodies)) in enumerate(zip(full,crop)):
        candidates = []
        for boxes, far in [(bodies,False),(far_bodies,True)]:
            for box, ankles in boxes:
                hit = person(box,ankles,calibration,far)
                if hit is not None:
                    candidates.append(hit)
        accepted = []
        for _,xy in sorted(candidates,key=lambda item:-item[0]):
            if any(np.linalg.norm(xy-p) < .75 for p in accepted):
                continue
            if sum((p[1] < 10)==(xy[1] < 10) for p in accepted) >= 2:
                continue
            accepted.append(xy)
        if silhouettes is not None:
            for x,y,w,h,area in sorted(silhouettes[i][1],key=lambda s:-s[4]):
                if sum(p[1]<10 for p in accepted)>=2:
                    break
                xy = ground((x,y),0,calibration)
                if not (0 <= xy[0] <= 10 and 0 <= xy[1] < 10):
                    continue
                if any(abs(xy[0]-p[0])<.95 and abs(xy[1]-p[1])<3 for p in accepted):
                    continue
                accepted.append(xy)
        output.append([t,[p.round(3).tolist() for p in accepted]])
    return output


def foreground_people(images, silhouettes, calibration):
    """Fast comparison mode for a fixed camera without pose detections."""
    bg = np.median([im[126:] for t,im in images[::max(1,len(images)//16)]],axis=0).astype(np.uint8)
    bodies = []
    for t,im in images:
        mask = np.uint8(np.max(cv2.absdiff(bg,im[126:]),axis=2)>35)*255
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((13,7),np.uint8))
        people = []
        for contour in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]:
            x,y,w,h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if area<400 or h<48 or w<16 or w/h>1.8 or h>220 or y+h>=413:
                continue
            px,py = ground((x+w/2,126+y+h),0,calibration)
            if not (10<py<=20 and 0<=px<=10):
                continue
            people.append([[x,126+y,x+w,126+y+h,.35+min(.3,area/18000)],[]])
        bodies.append([t,people])
    return combine(bodies,[[t,[]] for t,p in bodies],calibration,silhouettes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('start', type=float, help='clip time origin in seconds')
    parser.add_argument('model', type=Path)
    parser.add_argument('camera', type=Path, help='JSON pinhole + radial distortion fit')
    parser.add_argument('output', type=Path)
    parser.add_argument('--stride', type=int, default=6)
    parser.add_argument('--plai', action='store_true', help='mask the PLAI overlay before pose or foreground detection')
    parser.add_argument('--end', type=float, help='read interval from a full recording instead of an extracted clip')
    parser.add_argument('--silhouettes', action='store_true',
                        help='fill missed far-player detections using the offline masked background')
    parser.add_argument('--foreground-only', action='store_true',
                        help='estimate players from masked connected components alone')
    args = parser.parse_args()
    if (not args.foreground_only and not args.model.is_file()) or args.stride < 1:
        parser.error('specify a local pose checkpoint and a positive stride')
    calibration = json.loads(args.camera.read_text())
    if args.end is not None and not 0 <= args.start < args.end:
        parser.error('invalid interval')
    cache = args.end is not None or args.foreground_only or args.plai
    images = list(frames(args.video,args.start,args.stride,args.end,plai=args.plai)) if cache else None
    silhouettes = None
    if args.silhouettes or args.foreground_only:
        silhouettes = far_silhouettes(args.video,args.start,args.stride,images)
    if args.foreground_only:
        output = foreground_people(images,silhouettes,calibration)
    else:
        full = detect(args.video,args.start,args.model,args.stride,samples=images)
        crop = detect(args.video,args.start,args.model,args.stride,True,images)
        output = combine(full,crop,calibration,silhouettes)
    args.output.write_text(json.dumps(output,separators=(',',':'))+'\n')


if __name__ == '__main__':
    main()
