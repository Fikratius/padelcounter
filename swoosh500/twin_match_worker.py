"""Run the original PARI Twin pixel pipeline on a reconstructed match segment."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def run(scene, people, weights, calibration, out, start, near_team, mount):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    scene, people, weights, calibration = map(lambda p: str(Path(p).resolve()), (scene, people, weights, calibration))
    def call(*args):
        subprocess.run(args, check=True)
    rendered = out / 'rendered'
    call(sys.executable, '-m', 'benchmark.twin.pari', str(rendered), '--scene', scene, '--people', people, '--mount', str(mount), '--workers', '2')
    pixels = out / 'pixels'
    pixels.mkdir()
    for name in ('C1.mp4','C2.mp4','C3.mp4','C4.mp4','clock.json','video.json'):
        (pixels / name).hardlink_to(rendered / name)
    cnn, feet, tracks = (out / n for n in ('cnn.jsonl','feet.json','tracks.jsonl'))
    call(sys.executable, '-m', 'benchmark.twin.detector', str(pixels), weights, str(cnn), '--feet', str(feet), *(['--candidates',str(out/'candidates.json')] if os.environ.get('SWOOSH_TOPK_SHADOW')=='1' else []))
    call(sys.executable, '-m', 'benchmark.twin.reacquire', str(pixels), str(cnn), str(tracks))
    hashes = {}
    for mode in ('refined','strict'):
        pred = out / (mode+'.pred.json')
        call('node','benchmark/twin/replay.js',str(pixels),str(tracks),str(start),str(pred),'--feet',str(feet),'--near-team',str(near_team),'--calibration',calibration,'--mono-net','--departures',*(['--defer-low'] if mode=='strict' else []))
        hashes[pred.name] = hashlib.sha256(pred.read_bytes()).hexdigest()
    (out/'prediction-manifest.json').write_text(json.dumps(dict(predictions=hashes,scoreCertified=False,trainingPerformed=False),indent=2))

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('scene','people','weights','calibration','out'): p.add_argument(name,type=Path)
    p.add_argument('--start',type=float,required=True)
    p.add_argument('--near-team',type=int,choices=(0,1),required=True)
    p.add_argument('--mount',type=int,choices=(-1,1),required=True)
    run(**vars(p.parse_args()))
