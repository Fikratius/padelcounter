"""Review sheets with raw camera pixels only; no prediction/point labels."""
import base64, json,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2 as cv
import numpy as np
import imageio_ffmpeg
ROOT=Path(__file__).resolve().parents[2]/'research/padelvic-pilot'
SOURCES={
 'panasonic':'https://www.dropbox.com/scl/fi/hrzytt71wc92zaq8oq0fh/panasonic_final.mp4?rlkey=vhj3rp9xbmxhemmx24bkfnu55&dl=1',
 'gopro':'https://www.dropbox.com/scl/fi/pnzk74zghdxtybd9zb62a/gopro.mp4?rlkey=k3agl6p3ntigncx0dbu0jwu2e&dl=1'}
def sheet(r,cam,out,video):
    end=r['endframe']/50;start=max(0,end-1.6);width=720;height=390 if cam=='panasonic' else 480
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-v','error','-ss',str(start),'-i',str(video),'-t','3.2','-an','-vf',f'fps=5,scale={width}:{height}','-pix_fmt','bgr24','-f','rawvideo','-threads','1','pipe:1']
    p=subprocess.run(cmd,capture_output=True,timeout=100)
    frames=len(p.stdout)//(width*height*3)
    if p.returncode or frames<10:raise RuntimeError(f'{cam} {r["id"]} decode failed: exit={p.returncode}, frames={frames}, {p.stderr[-300:]}')
    # Use three columns, six samples around the nominal boundary. These are
    # approximate display timestamps; not suitable for exact contact timing.
    ids=[0,3,6,9,12,15];ids=[i for i in ids if i<frames]
    ims=np.frombuffer(p.stdout[:frames*width*height*3],np.uint8).reshape(frames,height,width,3)
    tile_h=height+26;board=np.full((2*tile_h,3*width,3),235,np.uint8)
    for k,i in enumerate(ids[:6]):
        y=(k//3)*tile_h;x=(k%3)*width
        board[y:y+height,x:x+width]=ims[i]
        cv.putText(board,f'{cam} | {start+i/5:.2f}s (approx)',(x+10,y+height+19),cv.FONT_HERSHEY_SIMPLEX,.6,(25,25,25),1,cv.LINE_AA)
    ok,encoded=cv.imencode('.jpg',board,[cv.IMWRITE_JPEG_QUALITY,72])
    if not ok:raise RuntimeError('jpeg encode')
    dst=out/f'{r["id"]}-{cam}.jpg';dst.write_bytes(encoded.tobytes())
    return {'id':r['id'],'camera':cam,'frames':frames,'start':start,'end':end,'file':dst.name}
def main(out):
    out.mkdir(parents=True,exist_ok=True)
    rows=json.loads((ROOT/'real10/results.json').read_text())
    # Preselected unreviewed full-length exchanges; never use predictions.
    selected=[r for r in rows if r['id'] in (1,3,5,9)]
    # Remote random seeks returned no frames; acquire a sequential prefix once.
    def prefix(cam):
        dst=out/(cam+'-prefix.mp4')
        cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-v','error','-rw_timeout','15000000','-i',SOURCES[cam],'-t','140','-map','0:v:0','-an','-c:v','copy','-y',str(dst)]
        p=subprocess.run(cmd,capture_output=True,timeout=140)
        if p.returncode or not dst.exists():raise RuntimeError(str(p.stderr[-500:]))
        return cam,dst
    with ThreadPoolExecutor(max_workers=2) as ex:videos=dict(ex.map(prefix,SOURCES))
    jobs=[(r,c,out,videos[c]) for r in selected for c in SOURCES]
    results=[]
    with ThreadPoolExecutor(max_workers=4) as ex:
        for fut in [ex.submit(sheet,*j) for j in jobs]:
            try:results.append(fut.result())
            except Exception as e:results.append({'error':str(e)})
    for p in videos.values():p.unlink(missing_ok=True)
    (out/'review-manifest.json').write_text(json.dumps(results,indent=2))
    print('REFERENCE_SHEETS '+json.dumps(results),flush=True)
    # Provide encoded evidence for review through authenticated job logs.
    # Split into short records; caller reconstructs only chosen sheet.
    for r in results:
        if 'file' not in r:continue
        b=base64.b64encode((out/r['file']).read_bytes()).decode()
        for i in range(0,len(b),6000):
            print(f'REF_IMAGE {r["file"]} {i//6000} {b[i:i+6000]}',flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
