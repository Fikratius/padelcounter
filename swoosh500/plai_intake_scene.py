"""Reconstruct a pinned PLAI intake for the offline four-camera renderer.

Usage: python -m swoosh500.plai_intake_scene COURT.mp4 intake.json marks.json OUT
       [--prior OTHER.jsonl]

marks.json contains montageSha256, intakeSha256 and marks, an array of static
[x, y, z, u, v] court landmarks in metres and 960x540 pixels. Before the scene
coordinate conversion x grows right and y towards the far wall. For --prior
also pin priorSha256. Use either an independent 30 Hz optical replay (.jsonl)
or a previously reconstructed offline PLAI scene (.json). The optional method
learns appearance from gravity fits on the input, without any outcome labels.
Only pass the rendered pixels directory to the judge.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import plai_sparse_recover as recovery
from . import plai_sparse_scene as sparse


def geometry(rows):
    """Accept only distinct static landmarks spread across both halves."""
    marks = np.asarray(rows)
    if (marks.ndim != 2 or marks.shape[1] != 5 or not 6 <= len(marks) <= 64
            or marks.dtype.kind not in 'iuf' or not np.isfinite(marks).all()):
        raise ValueError('Expected at least six [x,y,z,u,v] court marks')
    x, y, z, u, v = marks.T
    if (np.any(marks < 0) or np.any(x > 10) or np.any(y > 20) or np.any(z > 4)
            or np.any(u >= 960) or np.any(v >= 540)
            or np.any((u < 337) & (v < 153)) or np.any((u >= 623) & (v < 83))
            or len(np.unique(marks[:, :3], axis=0)) != len(marks)
            or len(np.unique(marks[:, 3:], axis=0)) != len(marks)
            or np.ptp(x) < 5 or y.min() >= 10 or y.max() <= 10):
        raise ValueError('Invalid or poorly distributed court marks')
    camera, rms = sparse.geometry(marks.astype(float))
    if not (0 < camera.center[0] < 10 and -3 < camera.center[1] < 3):
        raise ValueError('Expected the PLAI camera at the near end')
    return camera, rms


def clocks(report):
    """Validate both time bases. Return only frame times for reconstruction."""
    if (not isinstance(report, dict) or report.get('audioUsed') is not False
            or report.get('automaticLabels', False) is not False
            or report.get('training', False) is not False
            or report.get('downloaded', True) is not True):
        raise ValueError('Expected a silent, unlabelled review intake')
    clips = report.get('clips')
    if not isinstance(clips, list) or len(clips) not in (1, 3):
        raise ValueError('Expected one 300 s interval or three 60 s intervals')
    lengths = (2400,) if len(clips) == 1 else (480,)*3
    if report.get('maskedSamples', sum(lengths)) != sum(lengths):
        raise ValueError('Inconsistent masked sample count')
    start_after = 0
    clean = []
    for i, (clip, length) in enumerate(zip(clips, lengths)):
        if not isinstance(clip, dict):
            raise ValueError('Invalid clip metadata')
        first, start, pts = (clip.get(key) for key in ('firstFrame', 'start', 'ptsMs'))
        if (type(first) is not int or first != i*length
                or type(start) is not int or not start_after <= start <= 12000
                or not isinstance(pts, list) or len(pts) != length
                or any(type(t) is not int or not 0 <= t <= 12000000 for t in pts)):
            raise ValueError('Invalid clip order, start, frame count or PTS')
        # The intake selects the first exposure at or after each 125 ms target.
        # Keep the original 30 Hz ticks with millisecond rounding, never the
        # montage timestamps. A skipped or resampled exposure must not pass.
        stamps = np.asarray(pts)
        delay = stamps-start*1000-np.arange(length)*125
        ticks = (stamps-stamps[0])*.03
        if (delay.min() < 0 or delay.max() > 34
                or np.max(abs(ticks-np.rint(ticks))) > .04
                or not np.all(np.isin(np.diff(np.rint(ticks)), [3, 4]))):
            raise ValueError('Expected intact original 30 Hz presentation timestamps')
        start_after = start+length//8
        clean.append(dict(ptsMs=pts))
    return clean, lengths


def load_prior(path, config, report):
    """Discard everything except independent positions and eligibility flags."""
    if path.suffix == '.jsonl':
        from .plai_rig_judge import dots
        with path.open() as stream:
            header = json.loads(next(stream))
            if header.get('fps') != 30 or header.get('clockId') != 'twin-pixels':
                raise ValueError('Expected an independent virtual 30 Hz optical replay')
            stream.seek(0)
            positions = [[t, q.xyz if q else None] for t, _, q in dots(map(json.loads, stream))]
        return dict(positions=positions, source='PLAI', physicalCapture=False,
                    synthetic=True, offline=True, scoreEligible=False)
    source = json.loads(path.read_bytes())
    if (source.get('audioUsed', False) is not False
            or source.get('montageSha256') == config['montageSha256']
            or source.get('intakeSha256') == config['intakeSha256']
            or (report.get('videoSha256') and source.get('videoSha256') == report['videoSha256'])):
        raise ValueError('Expected an independent silent prior')
    return {k: source.get(k) for k in ('positions', 'source', 'physicalCapture',
                                       'synthetic', 'offline', 'scoreEligible')}


def source_samples(dense, clip):
    """Recover the 8 Hz view of a prior-assisted scene, without interpolants."""
    stamps = np.asarray(clip['ptsMs'])
    times = (stamps-stamps[0])/1000.
    positions, origins = [], []
    for t, k in zip(times, np.rint(times*30).astype(int)):
        origin = dense['provenance'][k]
        if origin not in ('gravity_anchor', 'bearing_with_depth_prior'):
            origin = None
        positions.append([float(t), dense['positions'][k][1] if origin else None])
        origins.append(origin)
    coverage = {k: dense['coverage'][k] for k in
                ('sourceFrames', 'sourcePositions', 'gravityAnchors', 'estimatedDepths', 'peopleCounts')}
    return dict(dense, positions=positions, provenance=origins, coverage=coverage)


def run(video, intake, marks, output, prior=None, *, local_colour=False):
    if output.exists():
        raise FileExistsError(output)
    raw = marks.read_bytes()
    config = json.loads(raw)
    pins = {'montageSha256': video, 'intakeSha256': intake}
    if prior is not None:
        pins['priorSha256'] = prior
    if not isinstance(config, dict) or set(config) != set(pins) | {'marks'}:
        raise ValueError('Expected static court marks and one SHA-256 per input')
    for key, path in pins.items():
        sparse._pin(path, config[key])
    report = json.loads(intake.read_bytes())
    clips, lengths = clocks(report)
    camera, rms = geometry(config['marks'])
    provenance = dict(marksSha256=hashlib.sha256(raw).hexdigest(),
                      overlayMasked=True, wallMasked=True, localColour=local_colour)
    args = dict(montage=config['montageSha256'], intake=config['intakeSha256'])
    if prior is None:
        data = sparse.observations(video, camera, rms, lengths, local_colour=local_colour)
        pairs = [sparse.scenes(cam, error, clip, dots, people, length=length, **args)
                 for (cam, error, dots, _, people), clip, length
                 in zip(data, clips, lengths, strict=True)]
    else:
        source = load_prior(prior, config, report)
        provenance.update(priorSha256=config['priorSha256'], learnedAppearance=True,
                          requireAppearanceMajority=True)
        data = list(sparse.observations(video, camera, rms, lengths, recovery.patches, local_colour=local_colour))
        scenes = recovery.recover(data, clips, source, lengths=lengths, require_majority=True, **args)
        pairs = [(source_samples(scene, clip), scene)
                 for scene, clip in zip(scenes, clips, strict=True)]
    for key, path in pins.items():
        sparse._pin(path, config[key])
    sparse._pin(marks, provenance['marksSha256'])
    output.mkdir(parents=True, exist_ok=False)
    for i, pair in enumerate(pairs):
        for suffix, scene in zip(('', '-30hz'), pair):
            with (output/f'clip-{i}{suffix}.json').open('x') as stream:
                json.dump(dict(scene, **provenance), stream, separators=(',', ':'), allow_nan=False)
    return [dense['coverage'] for _, dense in pairs]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('video', 'intake', 'marks', 'output'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--local-colour', action='store_true', help='Allow small highlights matching local red court bias')
    cli.add_argument('--prior', type=Path, help='Independent, unlabelled 30 Hz offline PLAI source')
    print(json.dumps(run(**vars(cli.parse_args())), allow_nan=False))
