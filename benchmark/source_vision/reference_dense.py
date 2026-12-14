"""Blind raw-camera review sheets, independent of all SWOOSH predictions.
Preserve native temporal order; show 12.5 fps / 15 fps samples and explicit
nominal source timestamps. No winner inference. Only limited research
review excerpts are exported, not the original recording.
"""
import base64,gzip,json,sys
from pathlib import Path
import cv2 as cv
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def run(video,cam,out,ids):
    out.mkdir(parents=True,exist_ok=True)
    reference=json.loads((ROOT/'benchmark/source_vision/reference_inventory.json').read_text())
    selected=[r for r in reference['rows'] if r['id'] in ids]
    if len(selected)!=len(ids):raise ValueError('unknown interval')
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened():raise ValueError('source unavailable')
    fps=float(cap.get(cv.CAP_PROP_FPS));total=int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    if abs(total/fps-reference['durationSeconds'])>1:raise ValueError('unexpected source duration')
    width=960;height=round(width*cap.get(cv.CAP_PROP_FRAME_HEIGHT)/cap.get(cv.CAP_PROP_FRAME_WIDTH))
    stride=4;manifest=[]
    try:
        for r in selected:
            lo=max(0,round((r['end']-2)*fps));hi=min(total,round((r['end']+2)*fps))
            if not cap.set(cv.CAP_PROP_POS_FRAMES,lo):raise ValueError('seek failed')
            images=[]
            for i in range(lo,hi):
                ok,im=cap.read()
                if not ok:raise ValueError('decode stopped '+str(i))
                pts=cap.get(cv.CAP_PROP_POS_MSEC)/1000
                if abs(pts-i/fps)>.003 or abs(cap.get(cv.CAP_PROP_POS_FRAMES)-(i+1))>.1:raise ValueError('clock error')
                if (i-lo)%stride==0:images.append((i,cv.resize(im,(width,height),interpolation=cv.INTER_AREA)))
            sheets=[]
            for a in range(0,len(images),8):
                group=images[a:a+8];tile=height+26;board=np.full((4*tile,2*width,3),235,np.uint8)
                for k,(i,im) in enumerate(group):
                    y=(k//2)*tile;x=(k%2)*width;board[y:y+height,x:x+width]=im
                    cv.putText(board,f'{cam} | {i/fps:.4f}s | frame {i}',(x+10,y+height+19),cv.FONT_HERSHEY_SIMPLEX,.6,(25,25,25),1,cv.LINE_AA)
                name=f'{r["id"]}-{cam}-{a//8:02}.jpg';ok,encoded=cv.imencode('.jpg',board,[cv.IMWRITE_JPEG_QUALITY,87])
                if not ok:raise ValueError('encode failed')
                (out/name).write_bytes(encoded.tobytes());sheets.append(name)
                # Emit one nominated interval into logs for visual inspection.
                if r['id']==9:
                    b64=base64.b64encode(encoded.tobytes()).decode()
                    for n in range(0,len(b64),6000):print(f'DENSE_IMAGE {name} {n//6000} {b64[n:n+6000]}',flush=True)
            manifest.append(dict(id=r['id'],camera=cam,start=lo/fps,end=hi/fps,sampleRate=fps/stride,nativeFps=fps,samples=len(images),sheets=sheets,clock='nominal_source_clock_not_cross_camera_certified',winner=None))
            print('DENSE_INTERVAL '+json.dumps(manifest[-1]),flush=True)
    finally:cap.release()
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),set(map(int,sys.argv[4:])))
