"""Video to experimental WPT estimates. Never reads the reference, even during scoring."""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from ..track_recovery.train import dump,sha
from . import context,recheck,sequence
from .extract import extract
from .rallies import HERE,UNIFORMS,predict


def replay(cache,profile,out):
    """Run from a newly created private cache. Save only compact estimates."""
    weights=HERE/'weights'
    out.mkdir(exist_ok=False,parents=True)
    predict(cache,profile,weights,out/'predictions.json')
    recheck.run(cache,profile,weights,out/'recheck.json',refresh=False)
    context.revise(cache,weights/'context.json',out/'recheck.json',out/'motion.json')
    motion=json.loads((out/'motion.json').read_bytes())
    result=sequence.revise(motion,first_game=True)
    dump(out/'sequence.json',dict(result,parentSha256=sha(out/'motion.json')))
    board=subprocess.run(['node',str(HERE.parents[1]/'engine/integration/wpt-estimated.js'),
                          str(out/'sequence.json')],stdout=subprocess.PIPE,check=True)
    (out/'score.json').write_bytes(board.stdout)
    return json.loads(board.stdout)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--kit',choices=UNIFORMS,required=True)
    p.add_argument('--zero-start-no-ad',action='store_true',required=True,
                   help='assume the first game starts at 0–0 with a deciding point at deuce')
    p.add_argument('--scratch',type=Path,help='parent for the temporary raw patch cache')
    a=p.parse_args()
    if not shutil.which('node') or a.out.exists():
        p.error('Node.js and a new output path are required')
    with tempfile.TemporaryDirectory(dir=a.scratch) as tmp:
        folder=Path(tmp)/'private'
        extract(a.video,folder)
        state=replay(folder,a.kit,a.out)
    print(json.dumps({k:state[k] for k in ('status','pointCount','games','displayPoints',
                                            'blockedBy','scoreEligible')},ensure_ascii=False))


if __name__=='__main__':
    main()
