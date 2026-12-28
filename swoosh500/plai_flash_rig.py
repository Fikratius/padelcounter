"""Offline optical diagnostic using one central enclosure with four lenses.

Candidate 3D positions and archived anonymised feet are renderer inputs only.
The isolated detector receives MP4 pixels and camera parameters. No render
truth, source pixels, impacts, candidate winners or reference reach the judge.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from .plai_twin_trial import WEIGHTS


def prepare(scene, packets, start, end):
    if (scene['source']!='PLAI' or scene['synthetic'] is not True
            or scene['physicalCapture'] is not False or scene['scoreEligible'] is not False
            or not scene['start']<=start<end<=scene['end']):
        raise ValueError('Expected provisional offline scene within recording')
    header = next(packets)
    if (header['clockId']!='twin-pixels' or header['mountSide']!=1
            or header['schema']!='swoosh-rays-v1' or header['fps']!=50):
        raise ValueError('Unexpected source of player locations')
    people = []
    for i,row in enumerate(packets):
        if not abs(row['t']-header['start']-i/50)<1e-6:
            raise ValueError('Discontinuous clock')
        if 'players' not in row or not start-.25<=row['t']<=end+.25:
            continue
        feet = [p['xy'] for p in row['players']['players'] if p['observed']]
        # pari.sample_people consumes the coordinates before world-Y inversion.
        people.append([row['t'],[[x,20-y] for x,y in feet]])
    if not people:
        raise ValueError('Missing player stream')
    return dict(scene,start=start,end=end), people


def run(src, optical, out, start, end):
    out = out.resolve()
    with optical.open() as f:
        scene,people = prepare(json.loads(src.read_text()),map(json.loads,f),start,end)
    out.mkdir(parents=True,exist_ok=False)
    for name, value in [('scene',scene),('people',people)]:
        (out/(name+'.json')).write_text(json.dumps(value,allow_nan=False))
    def call(mod,*args):
        subprocess.run([sys.executable,'-m',mod,*args], check=True)
    rendered,pixels = out/'rendered',out/'pixels'
    call('benchmark.twin.pari',rendered,'--scene',out/'scene.json','--people',out/'people.json',
         '--mount','1','--workers','4')
    pixels.mkdir()
    for name in ('C1.mp4','C2.mp4','C3.mp4','C4.mp4','clock.json','video.json'):
        (pixels/name).hardlink_to(rendered/name)
    call('benchmark.twin.long_match',pixels,WEIGHTS,out/'cnn.jsonl',out/'feet.json','--workers','4')
    call('benchmark.twin.reacquire',pixels,out/'cnn.jsonl',out/'raw.jsonl')
    call('benchmark.twin.track_support',out/'raw.jsonl',pixels/'video.json',out/'tracks.jsonl')
    with (out/'optical.jsonl').open('xb') as f:
        subprocess.run(['node','benchmark/twin/net-stream.js',out,str(start),'1','0','masked-rig'],
                       stdout=f,check=True)
    for name,options in [('session.json',[]),('net.jsonl',['--live'])]:
        with (out/name).open('xb') as f:
            result = subprocess.run(['node','tools/optical-score.js',*options,out/'optical.jsonl'],stdout=f)
            if result.returncode not in (0,2):
                result.check_returncode()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('src','optical','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--start',type=int,required=True)
    p.add_argument('--end',type=int,required=True)
    run(**vars(p.parse_args()))
