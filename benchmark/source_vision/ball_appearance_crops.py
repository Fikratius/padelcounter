"""Extract native-frame crops around measured proposals. No labels enter crop
coordinates or network inputs. Historical point labels are weak supervision,
NOT dense ball masks or verified negative classes."""
import argparse,json,math,gzip
from pathlib import Path
import cv2 as cv
import numpy as np
from stereo import ROOT,load
from source_clock_track_first import read_windows

def crop(img,xy,size=25):
    # Crop at the detector's actual pixel scale, without upsampling.
    return cv.getRectSubPix(img,(size,size),tuple(map(float,xy)))

def label_candidates(candidates,mark):
    # A tight positive gate, a wide unknown annulus. Never label ambiguous
    # candidates inside the ball vicinity as negative. Far negatives can
    # still contain another ball, reflection or uncertain source annotation.
    ds=[math.dist(p[:2],mark) for p in candidates]
    return np.array([1 if d<=3 else 0 if d>=20 else -1 for d in ds],np.int8)

def run(video,archive,cam,out):
    cv.setNumThreads(1)
    ref={**load(ROOT/'real13/anchors.json'),**load(ROOT/'real15/anchors.json')}
    ci=0 if cam=='panasonic' else 1;key=str(ci+1);height=810 if ci==0 else 1000
    meta=load(archive/f'{cam}-manifest.json');fps=meta['fps']
    items=sorted(ref.items(),key=lambda q:q[1][key][0][0])
    windows=[(max(0,(v[key][0][0]-2)/fps),(v[key][-1][0]+2)/fps) for _,v in items]
    ws=read_windows(archive/f'{cam}-ball.jsonl.gz',windows)
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened() or abs(cap.get(cv.CAP_PROP_FPS)-fps)>.01:raise ValueError('video clock')
    if [int(cap.get(cv.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))]!=meta['source_size']:raise ValueError('source dimensions')
    patches=[];native=[];temporal=[];ys=[];groups=[];frames=[];indices=[];areas=[];uv=[];logs=[];camera_scale=[];native_width=meta['source_size'][0]/1500;native_height=meta['source_size'][1]/height
    try:
        for (rid,labels),rows in zip(items,ws,strict=True):
            if not rows:raise ValueError('empty archive window')
            first=rows[0]['frame'];last=rows[-1]['frame'];imgs={};originals={};marks={int(f):(x,y) for f,x,y in labels[key]}
            if not cap.set(cv.CAP_PROP_POS_FRAMES,first) or abs(cap.get(cv.CAP_PROP_POS_FRAMES)-first)>.01:raise ValueError('seek mismatch')
            for fr in range(first,last+1):
                ok,im=cap.read()
                if not ok or int(cap.get(cv.CAP_PROP_POS_FRAMES))!=fr+1:raise ValueError('decode mismatch')
                imgs[fr]=cv.resize(im,(1500,height),interpolation=cv.INTER_AREA);originals[fr]=im
                # Process the preceding frame when its next image becomes
                # available. Bound memory to the three-frame crop window.
                f=fr-1
                if f-1 not in imgs or f not in marks:
                    for k in list(imgs):
                        if k<fr-2:del imgs[k];del originals[k]
                    continue
                row=rows[f-first];assert row['frame']==f
                cs=row['candidates'];ls=label_candidates(cs,marks[f])
                for i,(p,y) in enumerate(zip(cs,ls)):
                    xy=p[:2];x,z=xy
                    if not (13<=x<1500-13 and 13<=z<height-13):continue
                    pa=crop(imgs[f],xy);prev=crop(imgs[f-1],xy);nxt=crop(imgs[f+1],xy)
                    # Same spatial location, not a secretly annotated
                    # trajectory: the temporal channels expose actual motion.
                    patches.append(pa);temporal.append(np.stack([cv.absdiff(pa,prev),cv.absdiff(pa,nxt)]))
                    nx=(x+.5)*native_width-.5;ny=(z+.5)*native_height-.5
                    native.append(crop(originals[f],[nx,ny],49))
                    ys.append(y);groups.append(int(rid));frames.append(f);indices.append(i);areas.append(p[2]);uv.append(xy);camera_scale.append([native_width,native_height])
                for k in list(imgs):
                    if k<fr-2:del imgs[k];del originals[k]
            logs.append(dict(rally=int(rid),marked=len(marks),decoded=last-first+1))
    finally:cap.release()
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,patch=np.asarray(patches,np.uint8),native=np.asarray(native,np.uint8),temporal=np.asarray(temporal,np.uint8),y=np.asarray(ys,np.int8),group=np.asarray(groups),frame=np.asarray(frames),index=np.asarray(indices),area=np.asarray(areas),uv=np.asarray(uv),nativeScale=np.asarray(camera_scale),camera=cam)
    print('APPEARANCE_CROPS '+json.dumps(dict(camera=cam,candidates=len(ys),positive=int(np.sum(np.asarray(ys)==1)),negative=int(np.sum(np.asarray(ys)==0)),unknown=int(np.sum(np.asarray(ys)==-1)),windows=logs)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('video');p.add_argument('archive',type=Path);p.add_argument('camera',choices=['panasonic','gopro']);p.add_argument('out',type=Path);a=p.parse_args();run(a.video,a.archive,a.camera,a.out)
