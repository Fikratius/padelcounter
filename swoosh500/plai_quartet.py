"""Prepare the four-lens net replay. The judge only gets decoded detections.

This process alone can access the offline reconstruction. Use one distinct
output folder per uninterrupted video. No original camera pixels or reference
events are copied to the detector input directory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from benchmark.twin.pari import sample_people
from benchmark.twin.render import render_episode

FILES = ('C1.mp4', 'C2.mp4', 'C3.mp4', 'C4.mp4', 'clock.json', 'video.json')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def roster(stream):
    header = json.loads(next(stream))
    if (header['schema'] != 'swoosh-rays-v1' or header['clockId'] != 'twin-pixels'
            or header['mountSide'] != 1 or header['fps'] != 50):
        raise ValueError('Expected tracked player positions from archived replay')
    rows = []
    for i, row in enumerate(map(json.loads, stream)):
        if abs(row['t']-header['start']-i/50) > 1e-6:
            raise ValueError('Broken player clock')
        if 'players' in row:
            rows.append([row['t'], [p['xy'] for p in row['players']['players'] if p['observed']]])
    return rows


def prepare(scene, people):
    if (scene.get('source') != 'PLAI' or scene.get('physicalCapture') is not False
            or scene.get('synthetic') is not True or scene.get('scoreEligible') is not False
            or scene.get('offline') is not True):
        raise ValueError('Only offline PLAI reconstructions allowed')
    frames = scene['positions']
    pts = np.array([t for t, _ in frames])
    # One render tick per original decoded frame. Missing positions stay absent.
    if (len(pts) < 30 or not np.all(np.diff(pts) > 0)
            or not np.max(abs(pts-pts[0]-np.arange(len(pts))/30)) < .04):
        raise ValueError('Expected continuous 30 Hz source')
    rows = [[t, [[x, 20-y] for x, y in feet]] for t, feet in people]
    return dict(seed=49307, kind='plai_reconstruction', fps=30,
                xyz=[p for _, p in frames], feet=sample_people(rows, pts),
                start=0, end=len(pts)/30, synthetic=True, physicalCapture=False,
                scoreEligible=False, events=[], winner=None, source='offline monocular PLAI')


def render(path, out, players=None):
    scene = json.loads(path.read_text())
    if players is None:
        people = scene['people']
    else:
        with players.open() as stream:
            people = roster(stream)
    data = prepare(scene, people)
    out.mkdir(parents=True, exist_ok=False)
    render_episode(out/'private', data, mount=1, width=640, workers=4)
    pixels = out/'pixels'
    pixels.mkdir()
    for name in FILES:
        (pixels/name).hardlink_to(out/'private'/name)
    meta = dict(scene=digest(path), players=digest(players) if players else None,
                frames=len(data['xyz']), simulated=True, audioUsed=False,
                physicalCapture=False, scoreEligible=False,
                outputs={name: digest(pixels/name) for name in FILES})
    (out/'render.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--players', type=Path)
    render(**vars(p.parse_args()))
