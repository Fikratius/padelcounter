"""Audit actual decoded virtual camera streams, without reading reference labels."""
import argparse
import json
from pathlib import Path


def audit(root):
    import av
    result={}
    for i in range(1,5):
        name=f'C{i}'
        with av.open(str(root/(name+'.mp4'))) as video:
            stream=video.streams.video[0]
            count=0; last=None; nonmonotonic=0; black=0
            for frame in video.decode(stream):
                if frame.pts is None: raise ValueError(f'{name}: missing PTS')
                if last is not None and frame.pts<=last: nonmonotonic+=1
                last=frame.pts; count+=1
                if not frame.to_ndarray(format='gray').any(): black+=1
            result[name]=dict(frames=count,width=stream.width,height=stream.height,fps=float(stream.average_rate),blackFrames=black,nonmonotonicPTS=nonmonotonic)
    counts={v['frames'] for v in result.values()}
    ok=len(counts)==1 and all(v['frames']>0 and v['width']==1280 and v['height']==800 and v['fps']==50 and v['nonmonotonicPTS']==0 for v in result.values())
    return dict(cameras=result,passed=ok,physicalCapture=False,scoreCertified=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('pixels',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    r=audit(a.pixels);a.output.write_text(json.dumps(r,indent=2));raise SystemExit(0 if r['passed'] else 1)
