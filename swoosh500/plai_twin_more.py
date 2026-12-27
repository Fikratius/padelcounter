"""More development clips for Twin side training. No evaluation input."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from benchmark.plai_blind.replay import save, sha
from benchmark.source_vision.plai_visual import require_visual
from .plai_silent import PINS, archived
from .plai_twin_full import run, detect
from .plai_twin_outcome import MORE
from .plai_twin_trial import GEOMETRY, command


def extra(directory, pose, root, workers=2):
    if root.exists():
        raise FileExistsError(root)
    videos = {code:archived(directory,'456242'+code) for code,_,_ in MORE}
    for code, video in videos.items():
        if sha(video) != PINS['456242'+code][0]:
            raise ValueError('unexpected training source '+code)
    root.mkdir(mode=0o700, parents=True)

    def prepare(clip):
        code,start,end = clip
        d = root/f'rig-{code}-{start}'
        subprocess.run([sys.executable,'benchmark/source_vision/run_plai_pipeline.py',
                        videos[code],pose,d/'rig','--segment-start',str(start),
                        '--end',str(end),'--geometry',GEOMETRY,'--near-team','0',
                        '--reconstruct-only'],check=True)
        require_visual(json.loads((d/'rig/report.json').read_text()))
        run('benchmark.source_vision.plai_ballistic',d/'rig',pose,d/'extra.json')
        return d

    with ThreadPoolExecutor(max_workers=min(workers,2)) as pool:
        for (code,start,end),d in zip(MORE,pool.map(prepare,MORE)):
            run('benchmark.twin.pari',d/'rendered','--scene',d/'extra.json',
                '--people',d/'rig/people.json','--mount','1','--workers',str(workers))
            detect(d,workers)
            optical = d/'optical.jsonl'
            command(['benchmark/twin/net-stream.js',d,str(start),'1','0',f'plai-{code}-{start}'],optical)
            with optical.open() as stream:
                frames = sum(1 for _ in stream)-1
            if frames != (end-start)*50-9:
                raise ValueError('truncated training clip')
            save(dict(frames=frames,source=PINS['456242'+code][0],pose=sha(pose),
                      stream=sha(optical),audioUsed=False,scoreEligible=False),d/'source.json')
            print('Extra training observations',code,sha(optical),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('directory','pose','root'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--workers',type=int,choices=(1,2,3,4),default=2)
    os.umask(0o077)
    extra(**vars(parser.parse_args()))
