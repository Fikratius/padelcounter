"""End-view experiment on jersey colours. No OCR or team names.

At 6 Hz identify two distinctive shirts and use sustained, opposing
observations to decide which pair is near. Do not swap ends on the basis
of the *estimated* game count. A missing observation is not a crossing.
PLAI red-court calibration only, not a general player recogniser.
"""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from .plai_from_video import digest
from .plai_source_arc import MASKS

HZ = 6
WIDTH, HEIGHT = 480, 270
SIZE = WIDTH*HEIGHT*3//2
FILTER = "select='not(mod(n,5))'," + MASKS.replace('960:540', '480:270')


def roi():
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    keep = ((y > 16) & (abs(x-239) < 48+1.25*y)
            & ~((x < 169) & (y < 78)) & ~((x >= 311) & (y < 43)))
    return keep.astype(np.uint8)*255


def components(mask, minimum=7):
    _, _, sizes, centres = cv2.connectedComponentsWithStats(mask)
    usable = []
    for i in np.flatnonzero(sizes[1:, 4] >= minimum)+1:
        _, _, w, h, count = sizes[i]
        x, y = centres[i]
        scale = (y+17)/55
        if (w < 2 or h < 3 or w > 30*scale or h > 40*scale
                or not 4*scale*scale < count < 220*scale*scale):
            continue
        strength = count/scale**1.45 * min(1, h/w) * min(1, 1.7*w/h)
        usable.append((round(float(strength), 2), int(x), int(y)))
    return sorted(usable, reverse=True)


def classify(frame, background, zone):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    stationary = cv2.inRange(cv2.absdiff(frame, background), (0, 0, 0), (18, 18, 18))
    allowed = cv2.bitwise_and(zone, cv2.bitwise_not(stationary))

    def find(low, high):
        return components(cv2.bitwise_and(allowed, cv2.inRange(lab, low, high)))

    green = find((39, 0, 0), (240, 126, 120))
    black = find((4, 100, 110), (42, 137, 139))
    light = find((68, 73, 126), (252, 133, 170))
    blue = find((49, 85, 134), (200, 125, 172))
    return dict(green=green[:3], black=black[:3], light=light[:5], blue=blue[:4])


def frames(stream, count):
    for _ in range(count):
        pixels = stream.read(SIZE)
        if len(pixels) != SIZE:
            raise ValueError('Incomplete masked video')
        buf = np.frombuffer(pixels, np.uint8).reshape(HEIGHT*3//2, WIDTH)
        yield cv2.cvtColor(buf, cv2.COLOR_YUV2BGR_I420)
    if stream.read(1):
        raise ValueError('Unexpected extra frame')


def extract(stream, out, count):
    cv2.setNumThreads(1)
    zone = roi()
    bg = None
    with out.open('x') as dest:
        for i, frame in enumerate(frames(stream, count)):
            if bg is None:
                bg = frame.astype('float32')
            row = classify(frame, cv2.convertScaleAbs(bg), zone)
            if i % 3 == 0:
                cv2.accumulateWeighted(frame, bg, .04)
            print(json.dumps(dict(tick=i, scoreEligible=False, **row),
                             separators=(',', ':')), file=dest)


def main(video, output):
    # Explicit layout check: coordinates of the two masks are in native pixels.
    info = subprocess.check_output([
        'ffprobe', '-v', 'error', '-protocol_whitelist', 'file,pipe', '-f', 'mov',
        '-i', str(video), '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,r_frame_rate,nb_frames', '-of', 'json'])
    stream, = json.loads(info)['streams']
    if (stream['width'], stream['height'], stream['r_frame_rate']) != (1920, 1080, '30/1'):
        raise ValueError('Expected PLAI 1080p at 30 Hz')
    count = (int(stream['nb_frames'])+4)//5
    cmd = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-xerror', '-threads', '2',
           '-noautorotate', '-protocol_whitelist', 'file,pipe', '-f', 'mov', '-i',
           str(video), '-an', '-sn', '-dn', '-map', '0:v:0', '-filter_threads', '1',
           '-vf', FILTER, '-pix_fmt', 'yuv420p', '-fps_mode', 'passthrough',
           '-threads', '1', '-f', 'rawvideo', '-']
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            extract(proc.stdout, output, count)
        finally:
            proc.stdout.close()
        if proc.wait():
            raise ValueError('Failed to finish decoding')
    print(count, digest(output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('output', type=Path)
    main(**vars(parser.parse_args()))
