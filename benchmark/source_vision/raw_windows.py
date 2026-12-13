"""Decode consecutive original-resolution camera windows into calibration pixels.
Windows come from archived acquisition ranges, not reference winners.
"""
import argparse,json,math,time
from pathlib import Path
import cv2 as cv
from pixels import candidates
from stereo import ROOT,load,dump

def ranges(cam,fps):
    c=1 if cam=='panasonic' else 2
    for folder,ids in [('real13',[10,12,17,20]),('real15',[22,36,52])]:
        for rid in ids:
            old=load(ROOT/f'{folder}/cand-{rid}-{c}.json');ks=list(map(int,old))
            yield folder,rid,max(0,min(ks)-math.ceil(.22*fps)),max(ks)+math.ceil(.22*fps)
    yield 'known_net_control',2,round(36.15*fps),round(37.6*fps)
def run(video,cam,out):
    cv.setNumThreads(2);cap=cv.VideoCapture(str(video))
    if not cap.isOpened():raise RuntimeError('cannot decode')
    fps=float(cap.get(cv.CAP_PROP_FPS));w=int(cap.get(cv.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    expected=(3626,1960,50.) if cam=='panasonic' else (2806,1870,60000/1001)
    if (w,h)!=expected[:2] or abs(fps-expected[2])>.01:raise ValueError('unexpected original format')
    height=810 if cam=='panasonic' else 1000;segments=[];start=time.perf_counter()
    try:
        for folder,rid,first,last in ranges(cam,fps):
            seek=max(0,first-1);cap.set(cv.CAP_PROP_POS_FRAMES,seek)
            if abs(cap.get(cv.CAP_PROP_POS_FRAMES)-seek)>.01:raise RuntimeError('seek mismatch')
            window=[];rows=[]
            for n in range(seek,last+2):
                ok,im=cap.read()
                if not ok:raise RuntimeError(f'incomplete window {rid}: {n}')
                window.append(cv.resize(im,(1500,height),interpolation=cv.INTER_AREA))
                if len(window)==3:
                    q,total=candidates(*window,cap=96)
                    rows.append(dict(frame=n-1,t=(n-1)/fps,candidates=q,raw=total));window.pop(0)
            if [r['frame'] for r in rows]!=list(range(first,last+1)):raise RuntimeError('window frame loss')
            segments.append(dict(id=rid,split=folder,frames=rows))
            print('RAW_WINDOW '+json.dumps({'camera':cam,'id':rid,'frames':len(rows),'retained':sum(len(r['candidates']) for r in rows)}),flush=True)
    finally:cap.release()
    result=dict(camera=cam,fps=fps,size=[w,h],calibration_size=[1500,height],segments=segments,seconds=time.perf_counter()-start)
    dump(out,result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('video');p.add_argument('camera',choices=['panasonic','gopro']);p.add_argument('out');a=p.parse_args();run(a.video,a.camera,a.out)
