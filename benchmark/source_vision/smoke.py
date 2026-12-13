"""Tiny synthetic two-view video smoke test of the actual streaming interfaces."""
import gzip,json,subprocess,sys
from pathlib import Path
import cv2 as cv
import numpy as np
from stereo import ROOT,load
HERE=Path(__file__).resolve().parent
def run(out):
    out.mkdir(parents=True,exist_ok=True)
    cal=load(ROOT/'calibration.json')
    for index,(cam,fps,h) in enumerate([('panasonic',50,810),('gopro',60,1000)]):
        p=out/(cam+'.mp4')
        video=cv.VideoWriter(str(p),cv.VideoWriter_fourcc(*'mp4v'),fps,(1500,h))
        if not video.isOpened():raise RuntimeError('video encoder unavailable')
        c=cal[index]
        for i in range(fps):
            t=i/fps
            xyz=np.array([[3+3*t,5+4*t,1.3+1.5*t-.5*1.5*t*t]],float)
            uv=cv.projectPoints(xyz,np.asarray(c['r']),np.asarray(c['t']),np.asarray(c['K']),np.asarray(c['D']))[0][0,0]
            im=np.full((h,1500,3),40,dtype=np.uint8)
            cv.circle(im,tuple(np.rint(uv).astype(int)),4,(5,240,240),-1)
            video.write(im)
        video.release()
        subprocess.run([sys.executable,str(HERE/'full_camera.py'),str(p),cam,str(out/cam),'--limit',str(fps),'--player-hz','0'],check=True)
        p.unlink()
    # Synthetic player observations test interfaces, not the HOG detector.
    with gzip.open(out/'panasonic/panasonic-players.jsonl.gz','wt') as f:
        for i in range(11):
            players=[dict(side=-1 if k<2 else 1,xy=xy,appearance=[float(j==k) for j in range(4)]) for k,xy in enumerate([[2,3],[8,3],[2,17],[8,17]])]
            f.write(json.dumps(dict(frame=i*5,t=i*.1,players=players))+'\n')
    subprocess.run([sys.executable,str(HERE/'full_stereo.py'),str(out/'panasonic'),str(out/'gopro'),str(out/'stereo')],check=True)
    subprocess.run(['node',str(HERE/'full_replay.js'),str(out/'stereo'),str(out/'panasonic'),str(out/'replay')],check=True)
    d=load(out/'replay/full-replay-report.json')
    assert d['frames']==50 and d['sourceComplete'] is False
    assert d['team']['mapped']==11
    assert not d['points'] and d['fullMatchPass'] is False
    assert load(out/'stereo/source-manifest.json')['paired_frames']>0
    with gzip.open(out/'replay/source-and-virtual.jsonl.gz','rt') as f:assert sum(1 for _ in f)==50
    print('FULL_STREAM_SMOKE '+json.dumps({'frames':d['frames'],'paired':load(out/'stereo/source-manifest.json')['paired_frames'],'team_samples':d['team']['mapped'],'fip_points':0}),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
