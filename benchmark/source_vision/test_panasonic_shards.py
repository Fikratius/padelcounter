"""Use actual OpenCV decode and detector to check shard seams against whole-file decode."""
import tempfile
from pathlib import Path
import cv2 as cv
import numpy as np
from full_camera import run
from panasonic_shards import extract,merge,records
def main():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);video=root/'fixture.mp4';n=51
        writer=cv.VideoWriter(str(video),cv.VideoWriter_fourcc(*'mp4v'),50,(300,162))
        if not writer.isOpened():raise RuntimeError('fixture encoder unavailable')
        for i in range(n):
            im=np.full((162,300,3),70,np.uint8)
            cv.circle(im,(90+2*i,80+int(8*np.sin(i/5))),2,(0,255,255),-1)
            writer.write(im)
        writer.release()
        run(video,'panasonic',root/'whole',limit=n,player_hz=0)
        for start,end in [(0,13),(13,31),(31,n)]:
            extract(video,root/'shards'/str(start),start,end,n,0)
        q=merge(root/'shards',root/'joined',n)
        a=list(records(root/'whole'/'panasonic-ball.jsonl.gz'));b=list(records(root/'joined'/'panasonic-ball.jsonl.gz'))
        assert a==b and len(b)==n and q['seams_verified']==2
        assert any(r['ball'] for r in b), 'empty detector fixture'
        print('SHARD_TEST '+str({'frames':len(b),'identical_candidates':True,'seams':q['seams_verified']}))
if __name__=='__main__':main()
