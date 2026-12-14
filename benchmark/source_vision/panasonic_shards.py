"""Lossless-in-frame-index Panasonic extraction and strict shard assembly.
Each shard decodes one context frame on either side, with the original
candidate detector and the global 2 Hz player sampling grid.
"""
import argparse,gzip,json,math,time,hashlib,shutil
from pathlib import Path
import cv2 as cv
from pixels import candidates
from full_camera import line,audio,ROOT
from players import PlayerProposals

def extract(video,out,start,end,expected=219402,player_hz=2.,with_audio=False):
    out.mkdir(parents=True,exist_ok=True)
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened():raise ValueError('not decodable')
    fps=float(cap.get(cv.CAP_PROP_FPS));w=int(cap.get(cv.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    total=int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    if abs(fps-50)>1e-6 or total!=expected or h<=0 or abs(w/h-1500/810)/(1500/810)>.025:raise ValueError(f'wrong source {fps} {total} {w} {h}')
    if not (0<=start<end<=total):raise ValueError('bad shard')
    detector=None;status='not_requested'
    if player_hz>0:
        detector=PlayerProposals(json.loads((ROOT/'calibration.json').read_text())[0]);status='hog_unvalidated'
    stride=max(1,round(fps/player_hz)) if detector else 1
    lo=max(0,start-1);hi=min(total,end+1)
    if lo and not cap.set(cv.CAP_PROP_POS_FRAMES,lo):raise ValueError('seek failed')
    if abs(cap.get(cv.CAP_PROP_POS_FRAMES)-lo)>.1:raise ValueError('wrong seek index')
    n=nonempty=retained=precap=players=complete=0;pts_error=0.;last=-1.;window=[];clock=time.perf_counter()
    boundary={}
    def emit(out,i,q,raw=0):
        nonlocal n,nonempty,retained,precap
        if not start<=i<end:return
        if i!=start+n:raise ValueError('nonconsecutive shard output')
        line(out,dict(frame=i,t=i/fps,ball=q));n+=1;nonempty+=bool(q);retained+=len(q);precap+=raw
    try:
        with gzip.open(out/'panasonic-ball.jsonl.gz','wt',compresslevel=3) as ball,gzip.open(out/'panasonic-players.jsonl.gz','wt',compresslevel=3) as people:
            for i in range(lo,hi):
                ok,im=cap.read()
                if not ok:raise ValueError(f'early EOF {i}')
                pts=float(cap.get(cv.CAP_PROP_POS_MSEC))/1000
                if not math.isfinite(pts) or pts<=last or abs(pts-i/fps)>.002 or abs(cap.get(cv.CAP_PROP_POS_FRAMES)-(i+1))>.1:raise ValueError(f'wrong frame clock {i} {pts}')
                last=pts;pts_error=max(pts_error,abs(pts-i/fps))
                im=cv.resize(im,(1500,810),interpolation=cv.INTER_AREA)
                if i in (start-1,start,end-1,end):
                    boundary[str(i)]=hashlib.sha256(im.tobytes()).hexdigest()
                if detector and start<=i<end and i%stride==0:
                    q=detector.detect(im);line(people,dict(frame=i,t=i/fps,players=q));players+=1;complete+=len(q)==4 and sum(p['side']==-1 for p in q)==2
                window.append(im)
                if i==0:emit(ball,0,[])
                if len(window)==3:
                    q,raw=candidates(*window);emit(ball,i-1,q,raw);window.pop(0)
                if i==total-1:emit(ball,i,[])
                if (i-lo+1)%5000==0:print('SHARD_PROGRESS '+json.dumps(dict(start=start,end=end,decoded=i+1-lo,emitted=n)),flush=True)
    finally:cap.release()
    if n!=end-start:raise ValueError('incomplete shard')
    m=dict(start=start,end=end,expected=total,camera='panasonic',fps=fps,decoded=n,source_size=[w,h],calibration_size=[1500,810],clock='nominal_frame_index',decoder_pts_monotonic=True,max_nominal_pts_difference=pts_error,nonempty=nonempty,retained=retained,precap=precap,player_samples=players,complete_player_samples=complete,player_detector_status=status,player_stride=stride,boundary=boundary,elapsed=time.perf_counter()-clock)
    if with_audio:
        if start!=0:raise ValueError('audio only in first shard')
        m['audio']=audio(video,out/'panasonic-audio.npz')
    (out/'shard.json').write_text(json.dumps(m,indent=2));print('SHARD_COMPLETE '+json.dumps(m),flush=True)
    return m

def records(path):
    with gzip.open(path,'rt') as f:
        for l in f:yield json.loads(l)
def merge(root,out,expected=219402):
    out.mkdir(parents=True,exist_ok=True)
    shards=sorted([(json.loads(p.read_text()),p.parent) for p in root.rglob('shard.json')],key=lambda x:x[0]['start'])
    if not shards:raise ValueError('no shards')
    cursor=0;prior=None;sample_cursor=-1;count=0
    base=shards[0][0]
    with gzip.open(out/'panasonic-ball.jsonl.gz','wt',compresslevel=3) as ball,gzip.open(out/'panasonic-players.jsonl.gz','wt',compresslevel=3) as people:
        for m,d in shards:
            if m['start']!=cursor or m['expected']!=expected or m['decoded']!=m['end']-m['start'] or m['end']>expected:raise ValueError('shard gap or overlap')
            for k in ('fps','source_size','calibration_size','player_stride','player_detector_status'):
                if m[k]!=base[k]:raise ValueError('incompatible shard '+k)
            if prior:
                for i in (cursor-1,cursor):
                    if not prior['boundary'].get(str(i)) or prior['boundary'][str(i)]!=m['boundary'].get(str(i)):raise ValueError('seam image mismatch '+str(i))
            for r in records(d/'panasonic-ball.jsonl.gz'):
                if r['frame']!=cursor or abs(r['t']-cursor/base['fps'])>1e-8:raise ValueError('invalid ball timeline')
                line(ball,r);cursor+=1
            if cursor!=m['end']:raise ValueError('truncated shard')
            pc=0
            for r in records(d/'panasonic-players.jsonl.gz'):
                i=r['frame']
                if not m['start']<=i<m['end'] or i<=sample_cursor or i%base['player_stride'] or abs(r['t']-i/base['fps'])>1e-8:raise ValueError('invalid player timeline')
                if count and i-sample_cursor!=base['player_stride']:raise ValueError('missing player sample')
                sample_cursor=i;count+=1;pc+=1;line(people,r)
            if pc!=m['player_samples']:raise ValueError('player count mismatch')
            prior=m
    if cursor!=expected:raise ValueError('full timeline incomplete')
    if base['player_detector_status']!='not_requested' and count!=math.ceil(expected/base['player_stride']):raise ValueError('player grid incomplete')
    meta={k:base[k] for k in ('camera','fps','source_size','calibration_size','clock','player_detector_status')}
    for k in ('decoded','nonempty','retained','precap','player_samples','complete_player_samples','elapsed'):meta[k]=sum(m[k] for m,_ in shards)
    meta.update(duration=expected/base['fps'],limited=False,decoder_pts_monotonic=True,max_nominal_pts_difference=max(m['max_nominal_pts_difference'] for m,_ in shards),audio=base.get('audio',{'available':False}),shards=len(shards),seams_verified=len(shards)-1)
    if meta['audio']['available']:shutil.copyfile(shards[0][1]/'panasonic-audio.npz',out/'panasonic-audio.npz')
    (out/'panasonic-manifest.json').write_text(json.dumps(meta,indent=2));print('MERGED_PANASONIC '+json.dumps(meta),flush=True)
    return meta
if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    e=sub.add_parser('extract');e.add_argument('video',type=Path);e.add_argument('out',type=Path);e.add_argument('start',type=int);e.add_argument('end',type=int);e.add_argument('--expected',type=int,default=219402);e.add_argument('--player-hz',type=float,default=2.);e.add_argument('--audio',action='store_true')
    m=sub.add_parser('merge');m.add_argument('root',type=Path);m.add_argument('out',type=Path);m.add_argument('--expected',type=int,default=219402)
    a=p.parse_args()
    if a.cmd=='extract':extract(a.video,a.out,a.start,a.end,a.expected,a.player_hz,a.audio)
    else:merge(a.root,a.out,a.expected)
