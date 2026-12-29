"""Optional silent camera mosaic for reviewing a quartet simulation.

Show optical observations on their original frames. No predicted positions,
interpolation, scoreboard or reference labels. The separate score replay
continues to use publication time.
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .swoosh import isolated


def center(camera, direction):
    """Re-project a net-centred unit bearing into a 640 x 400 lens."""
    x, y, z = direction
    ray = (y, x, z)
    forward = np.dot(ray, camera['f'])
    if forward <= 0:
        return
    a = np.dot(ray, camera['r']) / forward
    b = np.dot(ray, camera['up']) / forward
    scale = 1 + camera['k1'] * min(6, a*a + b*b)
    u = round(320 + a * scale * camera['fx'])
    v = round(200 - b * scale * camera['fy'])
    if 0 <= u < 640 and 0 <= v < 400:
        return u, v


def observations(optical, count, fps=30):
    """Keep missing late exposures blank, never repeat the last detection."""
    rows = []
    with optical.open() as f:
        head = json.loads(next(f))
        if (head['schema'] != 'swoosh-rays-v1' or head['clockId'] != 'twin-pixels'
                or fps not in (30, 50) or head['fps'] != fps or head['mountSide'] != 1):
            raise ValueError('Expected matching quartet rate')
        for i, row in enumerate(map(json.loads, f)):
            if i >= count or not abs(row['t'] - head['start'] - i/fps) < 1e-6:
                raise ValueError('Camera and bearing clocks differ')
            rows.append(row['candidates'])
    if len(rows) < count - fps//5:
        raise ValueError('Truncated optical stream')
    return rows + [[] for _ in range(count-len(rows))]


def _frames(cameras, caps, rows, pipe, scale=1):
    mosaic = np.empty((800, 1280, 3), np.uint8)
    if scale == 2:
        cameras = [dict(c, fx=c["fx"]/2, fy=c["fy"]/2) for c in cameras]
    for i, rays in enumerate(rows):
        if not all(cap.grab() for cap in caps):
            raise ValueError('Truncated video')
        if i % 2:
            continue
        for j, (camera, cap) in enumerate(zip(cameras, caps)):
            ok, image = cap.retrieve()
            if not ok or image.shape != (400*scale, 640*scale, 3):
                raise ValueError('Invalid lens frame')
            if scale == 2:
                image = cv2.resize(image, (640, 400), interpolation=cv2.INTER_AREA)
            cv2.rectangle(image, (10, 10), (54, 36), (24, 29, 14), -1)
            cv2.putText(image, camera['name'], (18, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        .58, (235, 250, 245), 2, cv2.LINE_AA)
            for ray in rays:
                if camera['id'] != ray['camera']:
                    continue
                xy = center(camera, ray['direction'])
                if xy:
                    cv2.circle(image, xy, 12, (10, 18, 20), 4, cv2.LINE_AA)
                    cv2.circle(image, xy, 12, (80, 223, 255), 2, cv2.LINE_AA)
            y, x = j//2*400, j%2*640
            mosaic[y:y+400, x:x+640] = image
        pipe.write(cv2.cvtColor(mosaic, cv2.COLOR_BGR2YUV_I420))


def encode(pixels: Path, optical: Path, output: Path) -> None:
    """Encode every second exposure from four synchronous virtual cameras."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if output.resolve().is_relative_to(pixels.resolve()):
        raise ValueError('Keep the mosaic outside the input folder')
    isolated(pixels)
    info = json.loads((pixels / 'video.json').read_bytes())
    cameras = info['cameras']
    rows = observations(optical, info['count'], info['fps'])
    output.parent.mkdir(parents=True, exist_ok=True)
    caps = []
    previous = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        for camera in cameras:
            path = pixels / (camera['name'] + '.mp4')
            caps.append(cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1]))
            if not caps[-1].isOpened():
                raise ValueError('Cannot open lens recording')
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            movie = Path(tmp) / 'view.mp4'
            cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-f', 'rawvideo',
                   '-pix_fmt', 'yuv420p', '-s', '1280x800', '-r', str(info['fps']//2),
                   '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '3',
                   '-preset', 'veryfast', '-b:v', '500k', '-maxrate', '620k',
                   '-bufsize', '1000k', '-g', '30', '-pix_fmt', 'yuv420p',
                   '-movflags', '+faststart', str(movie)]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
                _frames(cameras, caps, rows, encoder.stdin, info["width"]//640)
            if encoder.returncode:
                raise subprocess.CalledProcessError(encoder.returncode, cmd)
            output.hardlink_to(movie)
    finally:
        for cap in caps:
            cap.release()
        cv2.setNumThreads(previous)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('pixels', 'optical', 'output'):
        cli.add_argument(key, type=Path)
    encode(**vars(cli.parse_args()))
