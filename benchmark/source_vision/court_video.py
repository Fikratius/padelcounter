"""Fixed end-camera diagnostic. Derive only court motion, ball pixels and audio peaks.
No scoreboard, reference events, match IDs or point labels are used as model inputs.
Coordinates and the hard privacy mask below describe the 16:9 end-court preset.
"""
import argparse, json, subprocess
from collections import deque
from pathlib import Path
import av
import cv2
import numpy as np


def transients(file, start, end, progressive=False):
    from scipy.signal import find_peaks
    pcm = subprocess.check_output(['ffmpeg','-nostdin','-v','error','-ss',str(start),
        '-i',str(file),'-t',str(end-start),'-vn','-ar','16000','-ac','1','-f','s16le','-'])
    samples = np.frombuffer(pcm,'<i2').astype('f')
    energy = np.abs(np.diff(samples[:len(samples)//80*80].reshape(-1,80),axis=1)).mean(1)
    def detect(prefix):
        if not len(prefix):
            return []
        peaks = find_peaks(prefix, distance=35, height=max(1800, np.median(prefix)*6))[0]
        return [[round(start+j*.005,3),round(float(prefix[j]))] for j in peaks]
    if not progressive:
        return detect(energy)
    # Recalculate the noise threshold and peak suppression using only the
    # audio already present at each replay step. Reuse a single PCM decode.
    steps = [start+i for i in range(1, int(end-start)+1) if start+i<end] + [end]
    return [[t,detect(energy[:int((t-start)*200)])] for t in steps]


def planes(frame, *, overlay=None):
    # Mask all pixels above the left gate including overlay margins before resizing or differencing.
    def plane(i, mode):
        p = frame.planes[i]
        a = np.frombuffer(p, np.uint8).reshape(p.height,p.line_size)[:,:p.width].copy()
        if overlay is None:
            a[:int(.235*p.height),:int(.301*p.width)] = 16 if i==0 else 128
        else:
            overlay(a, 16 if i==0 else 128)
        scaled = cv2.resize(a, (960,540), interpolation=mode)
        if i == 0:
            native = a if a.shape==(1080,1920) else cv2.resize(a,(1920,1080))
            return scaled, native[:180,585:1255].copy()
        return scaled
    if frame.format.name != 'yuv420p':
        frame = frame.reformat(format='yuv420p')
    gray, rear = plane(0, cv2.INTER_AREA)
    return gray, plane(1,cv2.INTER_NEAREST),plane(2,cv2.INTER_NEAREST), rear


def rear_frame(cache):
    # Keep one-pixel changes of direction at the far wall in 1920-wide coordinates.
    diff = cv2.subtract(cache[2][-1], cv2.max(cache[0][-1],cache[-1][-1]))
    peaks = []
    for c in cv2.findContours(cv2.inRange(diff,18,255),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h = cv2.boundingRect(c)
        if min(w,h)<2 or max(w,h)>15:
            continue
        roi=diff[y:y+h,x:x+w]
        yy,xx=np.nonzero(roi>=18)
        if len(xx)>=4:
            peaks.append([round(x+585+xx.mean(),1),round(y+yy.mean(),1),int(roi.max()),len(xx)])
    return [round(cache[2][0],4),peaks]


def court_frame(cache, mask):
    t, gray, cb, cr, _ = cache[2]
    past, future = cache[0][1], cache[4][1]
    positive = cv2.subtract(gray,cv2.max(past,future))
    peak = cv2.bitwise_and(cv2.inRange(positive,26,255),mask)
    peak &= cv2.inRange(gray,75,255)
    peak &= cv2.inRange(cb,0,133)
    peak &= cv2.inRange(cr,106,145)
    balls = []
    for c in cv2.findContours(peak,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h = cv2.boundingRect(c)
        if min(w,h)<2 or max(w,h)>24 or max(w,h)>4*min(w,h):
            continue
        roi = np.s_[y:y+h,x:x+w]
        ys,xs = np.nonzero(peak[roi])
        if len(xs)<4 or len(xs)>.9*(24**2):
            continue
        u = float(cb[roi][ys,xs].mean())
        val = float(positive[roi][ys,xs].mean())
        rank = (max(0,128-u)+3)*val*len(xs)**.4
        balls.append([round(x+float(xs.mean()),1),round(y+float(ys.mean()),1),len(xs),round(u,1),round(val),round(rank)])
    delta=cv2.bitwise_and(cv2.inRange(cv2.absdiff(past,future),24,255),mask)
    motion=[cv2.countNonZero(delta[a:b]) for a,b in [(0,110),(110,200),(200,335),(335,540)]]
    # Bright colored upper bodies on dark turf. Projected baseline occupancy on both sides.
    bodies=cv2.bitwise_and(cv2.inRange(gray,99,255),mask)
    occupancy=[]
    for y0,y1 in [(0,60),(60,110),(160,240),(240,310),(310,540)]:
        row=[]
        for x0,x1 in [(0,460),(460,960)]:
            p=bodies[y0:y1,x0:x1]
            row.append(cv2.countNonZero(cv2.morphologyEx(p,cv2.MORPH_OPEN,np.ones((6,6),np.uint8))))
        occupancy.extend(row)
    return [round(t,4),motion,occupancy,sorted(balls,key=lambda x:-x[-1])[:24]]


def extract(file,start,end,progressive=False,player_weights=None,player_hz=2,player_device='cpu', *, visual_only=False, plai=False, geometry=None, appearance_weights=None, appearance_device='cpu'):
    if not 0<=start<end:
        raise ValueError('invalid capture interval')
    if plai:
        if progressive:
            raise ValueError('PLAI does not support audio-assisted replay')
        if __package__:
            from .plai_visual import hide, metadata
        else:
            from plai_visual import hide, metadata
        visual_only = True
    mask = np.zeros((540,960),np.uint8)
    polygon = geometry['polygon'] if geometry else [[326,0],[592,0],[952,536],[10,536]]
    cv2.fillConvexPoly(mask,np.array(polygon,np.int32),255)
    if plai:
        hide(mask)
    else:
        mask[:128,:290]=0

    def masked_bgr(frame):
        im = frame.to_ndarray(format='bgr24')
        if plai:
            hide(im)
        else:
            im[:int(np.ceil(im.shape[0]*.235)),:int(np.ceil(im.shape[1]*.301))]=0
        return im

    cache, rows, rear = deque(maxlen=5),[],[]
    appearance = None
    color = deque(maxlen=5)
    if appearance_weights is not None:
        from pari_appearance import Appearance
        appearance = Appearance(appearance_weights, appearance_device)
    detector=None;players=[];last_player=-float('inf')
    if player_weights is not None:
        from players import YoloPlayerProposals
        if player_hz<=0:raise ValueError('invalid player cadence')
        f=355.2674532740699
        cal=dict(K=[[f,0,480],[0,f,270],[0,0,1]],D=[0,0,0,0,0],R=[[.9987601502,-.0497588957,.0014881761],[-.0322579721,-.6696719844,-.7419561015],[.0379155061,.7409881818,-.6704468128]],C=[5.01490787,-.09321346,4.3105978])
        detector=YoloPlayerProposals(cal,player_weights,player_device)
    with av.open(str(file)) as container:
        stream=container.streams.video[0]
        codec=stream.cctx if hasattr(stream,'cctx') else stream.codec_context
        if abs(codec.width/codec.height-16/9)>.01:
            raise ValueError('only the calibrated 16:9 preset is supported')
        codec.thread_count=4
        codec.thread_type='AUTO'
        container.seek(int(start/stream.time_base),stream=stream)
        for f in container.decode(stream):
            if f.time<start:continue
            if f.time>=end:break
            if detector is not None and f.time-last_player>=1/player_hz-1e-6:
                im=masked_bgr(f)
                ps=detector.detect(cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA))
                players.append(dict(t=f.time,readyAt=f.time+.1,players=ps,valid=len(ps)==4 and sum(p['side']==-1 for p in ps)==2))
                last_player=f.time
            if appearance is not None:
                color.append(masked_bgr(f))
            cache.append((f.time, *planes(f, overlay=hide if plai else None)))
            if len(cache)==5:
                row = court_frame(cache,mask)
                if appearance is not None:
                    row[3] = appearance.rank(row[3], [color[1],color[2],color[3]])
                rows.append(row)
                rear.append(rear_frame(cache))
    if not rows or rows[0][0]>start+.3 or rows[-1][0]<end-.3:
        raise ValueError('incomplete video interval')
    data=dict(schema='court-pixels-v1',preset='dark-court-end-16x9',start=start,end=end,
              mask=[0,0,.301,.235],netY=geometry['netY'] if geometry else 116,baselineY=geometry['baselineY'] if geometry else 345,midX=geometry['midX'] if geometry else 460,featureWidth=960,
              rows=rows,rear=rear)
    if detector is not None:data['players']=players
    if plai:
        data.update(metadata())
    if not visual_only:
        data['audioPrefixes' if progressive else 'audio']=transients(file,start,end,progressive)
    return data


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('video',type=Path)
    a.add_argument('start',type=float)
    a.add_argument('end',type=float)
    a.add_argument('out',type=Path)
    a.add_argument('--estimate',type=Path,help='also run the offline game estimator and save its JSON')
    a.add_argument('--near-team',type=int,choices=(0,1),help='team at camera end when starting at 0:0')
    a.add_argument('--defer-low',action='store_true',help='hold the estimated board at the first uncertain point')
    a.add_argument('--player-weights',type=Path)
    a.add_argument('--player-hz',type=float,default=2)
    a.add_argument('--player-device',default='cpu')
    a.add_argument('--progressive',action='store_true',help='replay successive one-second prefixes with independent audio thresholds')
    a.add_argument('--visual-only',action='store_true',help='skip all audio decoding for a virtual rig reconstruction')
    a.add_argument('--plai',action='store_true',help='apply the PLAI scoreboard mask and forbid audio')
    a.add_argument('--geometry',type=Path)
    a.add_argument('--appearance-weights',type=Path)
    a.add_argument('--appearance-device',default='cpu')
    args=a.parse_args()
    if (args.visual_only or args.plai) and (args.progressive or args.estimate):
        a.error('--visual-only cannot run an audio-assisted estimator')
    if (args.estimate is None)!=(args.near_team is None) or (args.defer_low and not args.estimate):
        a.error('specify --estimate and --near-team together to score a game')
    if args.video.resolve()==args.out.resolve() or (args.estimate and
            args.estimate.resolve() in (args.out.resolve(),args.video.resolve())):
        a.error('video, pixels and prediction must be distinct paths')
    cv2.setNumThreads(1)
    data=extract(args.video,args.start,args.end,args.progressive,args.player_weights,args.player_hz,args.player_device,
                 visual_only=args.visual_only, plai=args.plai, geometry=json.loads(args.geometry.read_text()) if args.geometry else None,
                 appearance_weights=args.appearance_weights, appearance_device=args.appearance_device)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(data,separators=(',',':'))+'\n')
    print(len(data['rows']),'masked video samples',flush=True)
    if args.estimate:
        args.estimate.parent.mkdir(parents=True,exist_ok=True)
        program=Path(__file__).with_name('end_court_game.js')
        subprocess.run(['node',str(program),str(args.out),str(args.near_team),str(args.estimate)]
                       + (['--defer-low'] if args.defer_low else []),check=True)
