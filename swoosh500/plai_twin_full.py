"""Full silent PLAI 219 trial. One optical session from start to EOF.

Run from repository root. Offline reconstruction is isolated from the court
score input. No OCR, ledger, point model, source positions or point boundaries
go into the continuous referee.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from benchmark.plai_blind.replay import save, sha
from benchmark.source_vision.plai_visual import require_visual
from .plai_silent import PINS, TEST
from .plai_twin_trial import CALIBRATION, GEOMETRY, WEIGHTS, command

# Video PTS start at 0.066 s, last video PTS is 2781.5771. Round up the
# end of its final exposure to a 50 Hz render tick. No audio stream probe.
END = 2781.62


def run(*args):
    subprocess.run([sys.executable,'-u','-m',*args],check=True)


def prepare(video,pose,root):
    if sha(video) != PINS[TEST][0]:
        raise ValueError('expected the locked PLAI 219 video')
    root.mkdir(exist_ok=False,mode=0o700,parents=True)
    save(dict(source=PINS[TEST][0], pose=sha(pose), geometry=sha(GEOMETRY),
              calibration=sha(CALIBRATION), detector=sha(WEIGHTS),
              audioUsed=False, physicalCapture=False),root/'provenance.json')
    subprocess.run([sys.executable,'benchmark/source_vision/run_plai_pipeline.py',
                    video,pose,root/'rig','--end',str(END),'--geometry',GEOMETRY,
                    '--near-team','0','--reconstruct-only'],check=True)


def render(root,pose,workers):
    rig = root/'rig'
    require_visual(json.loads((rig/'report.json').read_text()))
    scene = json.loads((rig/'scene.json').read_text())
    if scene['source'] != 'PLAI' or scene['start'] != 0 or scene['end'] != END:
        raise ValueError('not a complete PLAI scene')
    run('benchmark.source_vision.plai_ballistic',rig,pose,root/'extra.json')
    run('benchmark.twin.pari',root/'rendered','--scene',root/'extra.json',
        '--people',rig/'people.json','--mount','1','--workers',str(workers))


def detect(root,workers):
    pixels = root/'pixels'
    pixels.mkdir(mode=0o700)
    for name in ('video.json','clock.json','C1.mp4','C2.mp4','C3.mp4','C4.mp4'):
        (pixels/name).hardlink_to(root/'rendered'/name)
    run('benchmark.twin.long_match',pixels,WEIGHTS,root/'cnn.jsonl',root/'feet.json',
        '--workers',str(workers))
    run('benchmark.twin.reacquire',pixels,root/'cnn.jsonl',root/'tracks.jsonl')


def score(root):
    stream = root/'optical.jsonl'
    command(['benchmark/twin/net-stream.js',root,'0','1','0','plai-219-complete'],stream)
    command(['tools/optical-score.js','--live',stream],root/'net.jsonl',allow_partial=True)
    command(['tools/optical-score.js',stream],root/'session.json',allow_partial=True)
    audit = json.loads((root/'session.json').read_text())
    snapshots = [json.loads(row) for row in (root/'net.jsonl').read_text().splitlines()]
    check_report(audit,snapshots)
    files = [stream,root/'net.jsonl',root/'session.json',root/'tracks.jsonl',root/'feet.json',
             root/'provenance.json',*sorted((root/'pixels').iterdir())]
    if (root/'cnn.jsonl').is_file():
        files.append(root/'cnn.jsonl')
    seal = {str(p.relative_to(root)):sha(p) for p in files}
    print('Forecast sealed',save(seal,root/'sealed.json'),flush=True)


def check_report(audit, snapshots):
    # At 50 Hz, the exposure at END-0.2 is the last one that can be
    # published by EOF. Every earlier tick must pass, even if empty.
    if (audit['frames'] != round((END-.2)*50)+1 or audit['first'] != 0
            or abs(audit['last']-(END-.2)) > 1e-6 or audit['scoreEligible'] is not False):
        raise ValueError('incomplete observation clock')
    points = [e['pointId'] for e in snapshots if e['kind']=='point']
    if (not snapshots or snapshots[0]['kind'] != 'start'
            or any(row['seq'] != i+1 or row['published'] > END or row['scoreEligible'] is not False
                   or (i and row['published'] < snapshots[i-1]['published']) for i,row in enumerate(snapshots))
            or points != [p['id'] for p in audit['points']]
            or any(snapshots[-1][k] != audit['board'][k] for k in
                   ('status','sets','games','displayPoints','nearTeam','pointCount','pendingIds'))):
        raise ValueError('live screen diverged from optical ledger')


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('video','pose','root'):
        ap.add_argument(name,type=Path)
    ap.add_argument('--workers',type=int,choices=(1,2,3,4),default=2)
    arg = ap.parse_args()
    os.umask(0o077)
    prepare(arg.video,arg.pose,arg.root)
    render(arg.root,arg.pose,arg.workers)
    detect(arg.root,arg.workers)
    score(arg.root)
