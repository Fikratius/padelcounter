"""Reproduce the CPU experiment in a fresh directory, without external services."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BENCH = REPO/'benchmark/source_vision'
FIXTURE = BENCH/'results/rig-pari-20261218'


def run(*cmd):
    print('+',*cmd,flush=True)
    env = dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    subprocess.run(list(map(str,cmd)),check=True,cwd=REPO,env=env)


def module(name,*args):
    run(sys.executable,'-u','-m','benchmark.twin.'+name,*args)


CLIPS={'pari':(3740,0),'next':(3850,0),'control':(3978,0),'game28':(4087,0),'holdout':(4630,1)}


def rescore(root,clip='pari',departures=False):
    """Score only the four-camera observations. Check against the ledger afterwards."""
    start,near=CLIPS[clip]
    calibration=root/'calibration.json'
    if not calibration.exists():
        module('calibrate',root/'corpus',root/'ball/tracks.jsonl',calibration)
    modes={'':[],'.calibrated':['--calibration',calibration],
           '.refined':['--calibration',calibration,'--mono-net'],
           '.strict':['--calibration',calibration,'--mono-net','--defer-low']}
    if departures:
        for variant in ('.refined', '.strict'):
            modes[variant].append('--departures')
    for suffix,flags in modes.items():
        run('node',HERE/'replay.js',root/clip,root/(clip+'-tracks.jsonl'),start,
            root/(clip+suffix+'.pred.json'),'--feet',root/(clip+'-feet.json'),'--near-team',near,*flags)
    for suffix in modes:
        prefix=clip+suffix
        run(sys.executable,BENCH/'check_rig_pari.py',root/(prefix+'.pred.json'),
            FIXTURE/'score_events.csv',root/(prefix+'.check.json'))
        result=json.loads((root/(prefix+'.check.json')).read_text())
        print(prefix,'score',result['correctStates'],'/',result['referencePoints'],flush=True)
    module('viewer',root,'--clip',clip)
    module('viewer',root,'--clip',clip,'--refined')
    run('node',HERE/'verify.js',root,clip,*(['--departures'] if departures else []))
    run('node',HERE/'check-viewer.js',root/(clip+'.refined.html'))


def replay(root,clip='pari',source=None,workers=1,departures=False):
    if not (root/clip/'video.json').exists():
        folder=source or (FIXTURE if clip=='pari' else HERE/'fixtures')
        name='primary' if clip=='pari' else clip
        module('pari',root/clip,'--scene',folder/(name+'.scene.json'),
               '--people',folder/(name+'.enhanced.people.json'),'--workers',workers)
    tracks = root/(clip+'-tracks.jsonl')
    raw = root/(clip+'-cnn.jsonl') if departures else tracks
    module('detector',root/clip,root/'ball/ball.pt',raw,'--feet',root/(clip+'-feet.json'))
    if departures:
        module('reacquire',root/clip,raw,tracks)
    rescore(root,clip,departures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--seed',type=int,default=10400)
    parser.add_argument('--count',type=int,default=70)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--pari',action='store_true',help='also run the archived 110 s game')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--replay-only',action='store_true',help='use existing weights and regenerate PARI outputs')
    group.add_argument('--rescore-only',action='store_true',help='reuse pixel tracks and recompute scoring and evaluation')
    parser.add_argument('--clip',choices=CLIPS,default='pari')
    parser.add_argument('--departures',action='store_true',help='recover local peaks on replay and score stereo departures in refined and strict modes')
    parser.add_argument('--source',type=Path,help='directory with an archived scene and people coordinates')
    args = parser.parse_args()
    root = args.out.resolve()
    source=args.source.resolve() if args.source else None
    if args.rescore_only:
        rescore(root,args.clip,args.departures)
        return
    if args.replay_only:
        if not (root/'ball/ball.pt').is_file():
            parser.error('replay requires ball/ball.pt')
        replay(root,args.clip,source,min(args.workers,4),args.departures)
        return
    if args.count<10 or args.seed<0 or args.workers<1:
        parser.error('need at least 10 episodes, a nonnegative seed and a positive worker count')
    root.mkdir(exist_ok=False,parents=True)
    module('render',root/'corpus','--count',args.count,'--seed',args.seed,'--workers',args.workers)
    module('proposals',root/'corpus',root/'crops','--expect',args.count)
    module('train',root/'corpus',root/'crops',root/'ball')
    module('event_model',root/'ball/tracks.jsonl',root/'event')
    module('decision',root/'ball/tracks.jsonl',root/'event/event_model.pt',root/'decisions.jsonl')
    if args.pari:
        replay(root,args.clip,source,min(args.workers,4),args.departures)
    module('audit',root,root/'results')
    sample = root/'corpus'/f'e{args.seed+args.count-1:06d}'
    module('review',sample,root/'demo.mp4','--tracks',root/'ball/tracks.jsonl')


if __name__=='__main__':
    main()
