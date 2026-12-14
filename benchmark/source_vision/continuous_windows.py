"""Consecutive native video windows selected before inference."""
import sys,json,math
from pathlib import Path
from stereo import dump
def make(cam,out):
    fps=50. if cam=='panasonic' else 60000/1001
    w,h,ch=(3626,1960,810) if cam=='panasonic' else (2806,1870,1000)
    # Two development windows around prior controls plus a new arbitrary
    # later interval. Not independent ground truth for the latter.
    intervals=[(2,'known_net_control',33.,41.),(12,'real13',192.,200.),(1000,'unlabeled_later',1800.,1805.)]
    d=dict(camera=cam,fps=fps,size=[w,h],calibration_size=[1500,ch],segments=[])
    for id,split,lo,hi in intervals:
        rows=[dict(frame=f,t=f/fps) for f in range(math.ceil(lo*fps),math.ceil(hi*fps))]
        d['segments'].append(dict(id=id,split=split,frames=rows))
    Path(out).parent.mkdir(parents=True,exist_ok=True);dump(out,d)
if __name__=='__main__':make(*sys.argv[1:3])
