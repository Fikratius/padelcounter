"""Run the five fixed private PLAI clips on the four-camera CPU bench.

No review ledger is accepted here. Predictions are made for every interval
before any comparison against independently annotated outcomes.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from benchmark.plai_blind.replay import save, sha
from benchmark.source_vision.plai_ballistic import Camera, recover
from benchmark.source_vision.plai_visual import require_visual
from .plai_silent import PINS, archived
from .plai_twin_outcome import TRAIN, fit, predict
from .twin_match_worker import run

WEIGHTS = Path('research/plai-cloud-dec24/extended-learning/v3/v3-shadow-ball.pt')
CALIBRATION = Path('benchmark/twin/results/calibration.json')
GEOMETRY = Path('benchmark/source_vision/plai_geometry_experimental.json')
END = {'152':450, '154':560, '232':1490}
EVAL = (('219',150,360), ('219',360,480))


def command(args, output, *, allow_partial=False):
    with output.open('xb') as f:
        result = subprocess.run(['node', *args],stdout=f)
    if not (allow_partial and result.returncode == 2):
        result.check_returncode()


def render(video, pose, root, code, begin, end, ballistic):
    d = root/f'rig-{code}-{begin}'
    subprocess.run([sys.executable,'benchmark/source_vision/run_plai_pipeline.py',
                    video,pose,d,'--segment-start',str(begin),'--end',str(end),
                    '--geometry',GEOMETRY,'--near-team','0','--reconstruct-only'],check=True)
    require_visual(json.loads((d/'report.json').read_text()))
    scene = d/'scene.json'
    if ballistic:
        camera = Camera(json.loads(pose.read_text()))
        raw = json.loads(scene.read_text())
        chunks = (json.loads(p.read_text()) for p in sorted(d.glob('chunk-*/pixels.json')))
        scene = d/'added.json'
        save(recover(raw,camera,chunks),scene)
    worker = d/'twin'
    run(scene,d/'people.json',WEIGHTS,CALIBRATION,worker,begin,0,1)
    optical = d/'optical.jsonl'
    # Near=A and far server are assumptions for a fresh diagnostic fragment.
    # Neither is passed as a feature to the winner classifier.
    command(['benchmark/twin/net-stream.js',worker,str(begin),'1','0',f'plai-{code}-{begin}'],optical)
    command(['tools/optical-score.js','--live',optical],d/'net.jsonl',allow_partial=True)
    command(['tools/optical-score.js',optical],d/'session.json',allow_partial=True)
    files = [optical, d/'net.jsonl', d/'session.json', worker/'tracks.jsonl', worker/'feet.json',
             *(worker/'pixels'/name for name in ('clock.json','video.json','C1.mp4','C2.mp4','C3.mp4','C4.mp4'))]
    save({str(p.relative_to(d)):sha(p) for p in files},d/'sealed.json')
    return d


def trial(videos, labels, pose, root, *, ballistic=False):
    root.mkdir(mode=0o700,exist_ok=False,parents=True)
    paths = {}
    for code in (*END,'219'):
        source = '456242'+code
        video = archived(videos,source)
        if sha(video) != PINS[source][0]:
            raise ValueError('unexpected video bytes '+code)
        paths[code] = video
    save(dict(inputHashes={code:PINS['456242'+code][0] for code in paths},
              pose=sha(pose), calibration=sha(CALIBRATION), weights=sha(WEIGHTS),
              geometry=sha(GEOMETRY), ballistic=ballistic, physicalCapture=False,
              audioUsed=False, scoreCertified=False),root/'sources.json')
    for code, begin in TRAIN:
        render(paths[code],pose,root,code,begin,END[code],ballistic)
    weights = root/'outcome.json'
    frozen = save(fit(root,labels),weights)
    print('Trial model',frozen,flush=True)
    for code, begin, end in EVAL:
        d = render(paths[code],pose,root,code,begin,end,ballistic)
        if sha(weights) != frozen:
            raise RuntimeError('model changed after training')
        out = d/'conditional.jsonl'
        with out.open('x') as f:
            for row in predict(json.loads(weights.read_text()),d/'optical.jsonl'):
                print(json.dumps(row,allow_nan=False),file=f)
        print('Forecast',begin,sha(out),flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ('videos','labels','pose','root'):
        ap.add_argument(arg,type=Path)
    ap.add_argument('--ballistic',action='store_true')
    trial(**vars(ap.parse_args()))
