"""Red-court PLAI source-camera diagnostic. Never feed its output to the net referee.

Build plai_spots.cpp locally, then run 'extract'. Measure centres in 960 x 540
pixels. For every frame keep a competing set of short tracks with up to two
missed frames. Require chroma support, motion and low acceleration. No missing
pixel is output, even when a path crosses a gap. A centre is irrevocable
after 12 more frames. This is a reconstruction experiment, not a court sensor.
"""
import argparse
from collections import deque
import json
from math import hypot, isfinite
from pathlib import Path
import subprocess

MASKS = ('drawbox=0:0:674:306:black:fill,drawbox=1246:0:674:166:black:fill,'
         'scale=960:540:flags=area')
LAG = 12


def extract(video, executable, output):
    """Refuse other layouts or a clock skew of more than one frame."""
    source = ['-protocol_whitelist', 'file,pipe', '-f', 'mov', '-i', str(video)]
    probe = subprocess.check_output([
        'ffprobe', '-v', 'error', *source, '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,r_frame_rate,nb_frames:packet=pts_time',
        '-of', 'json'])
    info = json.loads(probe)
    stream, = info['streams']
    if (stream['width'], stream['height'], stream['r_frame_rate']) != (1920, 1080, '30/1'):
        raise ValueError('Expected native 1080p at 30 Hz')
    pts = sorted(float(p['pts_time']) for p in info['packets'])
    if (not pts or len(pts) != int(stream['nb_frames']) or
            any(not isfinite(t) or abs((t-pts[0])*30-i) > 1 or
                (i and not 0 < t-pts[i-1] < .055) for i,t in enumerate(pts))):
        raise ValueError('Broken source clock')
    args = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-xerror', '-threads', '3',
            '-noautorotate', *source, '-an', '-sn', '-dn', '-map', '0:v:0',
            '-filter_threads', '1', '-vf', MASKS, '-pix_fmt', 'yuv444p',
            '-fps_mode', 'passthrough', '-threads', '1', '-f', 'rawvideo', '-']
    with output.open('xb') as f, subprocess.Popen(args, stdout=subprocess.PIPE) as decoder:
        try:
            subprocess.run([str(executable.resolve())], stdin=decoder.stdout, stdout=f, check=True)
        finally:
            decoder.stdout.close()
        if decoder.wait():
            raise ValueError('Incomplete decode')
    with output.open() as f:
        if sum(1 for _ in f) != len(pts):
            raise ValueError('Packet count mismatch')


def read(lines, *, strict=False):
    for i, line in enumerate(lines):
        fields = line.split()
        if not fields or int(fields[0]) != i or (len(fields)-1) % 7 or len(fields) > 113:
            raise ValueError('Invalid candidate packet')
        blob = []
        for k in range(1, len(fields), 7):
            q,x,y,a,b,u,v = map(float, fields[k:k+7])
            if not (0 <= x < 960 and 0 <= y < 540 and 1 <= a <= 26 and 1 <= b <= 26
                    and 0 <= u <= 255 and 0 <= v <= 255 and isfinite(q)):
                raise ValueError('Invalid centre')
            if (x < 337 and y < 153) or (x >= 623 and y < 83):
                raise ValueError('Masked pixel')
            # Keep weak hits for distant balls and occlusion edges. Bright
            # line/footwear highlights alone must not confirm a path.
            # Far players can have yellow or green jerseys. Reject patches
            # larger than the apparent ball, allowing directional blur.
            weak = not strict and y < 205 and u <= 124 and v >= 140 and max(a,b) <= 4 and a*b >= 2 and a*b <= 12
            if ((u <= 119 or weak) and q >= -110 and v >= 110
                    and min(a,b) <= 4.2 + y*.015 and max(a,b) <= 8+y*.032):
                blob.append((i,x,y,q,u,weak))
        # Green clothing generates many co-moving fragments. Suppress
        # low-contrast seeds crowded by other objects in this frame.
        yield [p for p in blob if p[4] <= 95 or
               sum(abs(p[1]-z[1]) < 14 and abs(p[2]-z[2]) < 16 for z in blob) <= 2]


def extend(point, history):
    i,x,y,q,u,weak = point
    edges = []
    for dt, frame in enumerate(reversed(history),1):
        for prev, paths in frame:
            _,px,py,_,_,_ = prev
            dx,dy = (x-px)/dt, (y-py)/dt
            speed = hypot(dx,dy)
            if not 0.65 <= speed <= 58:
                continue
            best = None
            rank = -1.
            for vx,vy,track in paths:
                diff = hypot(dx-vx, dy-vy)
                gate = 1.55 + .18*speed + .45*(dt-1)
                if dx*vx+dy*vy <= 0 or diff > gate:
                    continue
                value = len(track) - diff/gate
                if value > rank:
                    rank = value
                    best = track
            # New seeds allow immediate recovery after a bounce or racket hit.
            edges.append((dx,dy,(prev,point)))
            if rank > -1.:
                edges.append((dx,dy,(*best[-6:],point)))
    return edges


def track(frames):
    history = deque(maxlen=3)
    confirmed = {}
    for i, hits in enumerate(frames):
        current = []
        for point in hits:
            paths = extend(point,history)
            current.append((point,paths))
            for vx,vy,path in paths:
                if len(path) < 4 or i-path[0][0] > LAG:
                    continue
                displacement = hypot(point[1]-path[0][1],point[2]-path[0][2])
                # At the rear wall the image is often dominated by red
                # floor even inside the moving blob. Require agreement
                # across five frames before relaxing the chroma gate.
                far = (len(path) >= 5 and sum(p[5] for p in path) >= 4
                       and max(p[2] for p in path) < 205
                       and sum(p[5] for p in path) >= len(path)-1)
                if displacement < (6 if far else 9) or displacement < (0.95 if far else 1.65)*(i-path[0][0]):
                    continue
                strong = sum(p[4] <= 109 and p[3] >= -45 for p in path)
                if displacement >= 15 and max(p[2] for p in path) < 165:
                    strong += sum(119 >= p[4] > 109 and p[3] >= -25 for p in path)
                if not far and strong < 2 and not (len(path) >= 6 and strong and displacement >= 16):
                    continue
                rank = (strong >= 2, min(displacement,45) + 2*len(path),
                        strong, sum(p[3] for p in path))
                for p in path:
                    if p[0] not in confirmed or rank > confirmed[p[0]][0]:
                        confirmed[p[0]] = rank,p
        history.append(current)
        j = i-LAG
        if j in confirmed:
            _,(_,x,y,q,u,_) = confirmed.pop(j)
            yield dict(frame=j, t=round(j/30,6), x=x, y=y, readyFrame=i,
                       provenance='source_candidate', scoreEligible=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    cmd = sub.add_parser('extract')
    cmd.add_argument('video', type=Path)
    cmd.add_argument('executable', type=Path)
    cmd.add_argument('spots', type=Path)
    cmd = sub.add_parser('track')
    cmd.add_argument('spots', type=Path)
    cmd.add_argument('output', type=Path)
    cmd.add_argument('--strict', action='store_true', help='Disable weak red-background tracks')
    a = p.parse_args()
    if a.action == 'extract':
        extract(a.video, a.executable, a.spots)
    else:
        with a.spots.open() as f, a.output.open('x') as out:
            for r in track(read(f, strict=a.strict)):
                print(json.dumps(r,allow_nan=False), file=out)
