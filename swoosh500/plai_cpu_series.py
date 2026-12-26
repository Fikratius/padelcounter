"""One bounded free CPU experiment. Replay, train and review stay separate."""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from benchmark.plai_input.intake import private_path
from . import plai_cycle as cycle
from .plai_backlog import KNOWN


TRAIN, TEST = '456242152', '456242219'
PINS = {k.split('_')[-1]: v for k,v in KNOWN.items()}
PINS[TEST] = '4c876f5263ac353c921136c7cb80b699bf52a72791cea74e8c4180b5bd041086'
VERSION = 'plai-cpu-series-v1'


def plan():
    pins = cycle.preview_metadata()
    seeds = json.loads((cycle.ROOT/'swoosh500/kaggle/plai-ten-v2/catalog.json').read_bytes())
    cycle.check(all(cycle.VK+k in seeds and cycle.sha(v) for k,v in PINS.items()), 'invalid source pins')
    start = pins.PREFIX['plai-'+TRAIN]
    cycle.check(start == 60 and PINS[TRAIN] == cycle.KNOWN[TRAIN], 'changed training prefix')
    return dict(schema=VERSION, start=start, train=TRAIN, test=TEST,
                originals=PINS, cpuOnly=True, paidFallback=False, submitted=False,
                scoreEligible=False, changesProduction=False)


@contextmanager
def locked(root):
    import fcntl
    root = private_path(root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    cycle.check(not root.stat().st_mode & 0o077, 'use a private directory with mode 0700')
    with (root/'.cpu.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield root


def install(path, raw):
    """Never overwrite or publish a partially written checkpoint."""
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(raw)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)


def source_file(root, source, fetch):
    dest = root/(source+'.mp4')
    if dest.is_symlink():
        raise ValueError('symlink media rejected')
    if not dest.exists():
        cycle.check(fetch, 'original missing; fetch is opt-in')
        with tempfile.TemporaryDirectory(dir=root) as temp:
            media = Path(temp)/'source.mp4'
            cmd = [sys.executable,'-m','yt_dlp','--ignore-config','--no-playlist','--no-progress',
                   '--socket-timeout','30','--retries','1','--max-filesize','1800M','-f','url1080',
                   '-o',str(media),'https://vkvideo.ru/video'+cycle.VK+source]
            try:
                result = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL, timeout=600)
            except subprocess.TimeoutExpired:
                raise ValueError('media request timed out') from None
            cycle.check(result.returncode==0 and media.is_file(), 'original unavailable')
            cycle.check(cycle.digest(media)==PINS[source], 'unrecognized download')
            media.chmod(0o600)
            os.link(media,dest)
    cycle.check(dest.is_file() and cycle.digest(dest)==PINS[source], 'changed original')
    return dest


def blind(path, root, source):
    from benchmark.plai_blind.replay import replay, save
    location = root/(source+'-blind-v1.json')
    sealed = location.with_suffix('.sha256')
    if location.exists() or sealed.exists():
        cycle.check(location.is_file() and sealed.is_file() and not (location.is_symlink() or sealed.is_symlink())
                    and cycle.digest(location)==sealed.read_text().strip(), 'incomplete or changed forecast')
        doc = json.loads(location.read_bytes())
        cycle.check(doc['videoSha256']==PINS[source] and doc['overlayMasked'] is True
                    and doc['referenceProvided'] is False and doc['method']=='wpt-motion-on-plai-v1',
                    'incompatible cached prediction')
    else:
        doc = replay(path, dict(format='golden', setsToWin=2), PINS[source])
        digest = save(doc, location)
        install(sealed, (digest+'\n').encode())
    return dict(source=source, seconds=doc['duration'], videoSha256=doc['videoSha256'],
                predictionSha256=cycle.digest(location), samples=doc['samples'], cuts=len(doc['cuts']),
                windows=len(doc['points']), reasons=dict(Counter(w['reason'] or 'side_vote' for w in doc['points'])),
                projectedPointPrefix=doc['projectedFromZero']['pointCount'], scoreCertified=False)


def learn(root, fetch):
    """Fixed checkpoints. No early stopping, tuning or data-dependent branch on test results."""
    from benchmark.plai_crossfit import motion
    config = plan()
    path = source_file(root, TRAIN, fetch)
    motion_train, _ = motion.extract(path, motion.TRAIN_SECONDS, PINS[TRAIN], skip=config['start'])
    stages = []
    for seconds in (120, 600, None):
        selected = motion_train if seconds is None else motion_train[:seconds*motion.HZ]
        if len(selected) < 62*motion.HZ:
            continue
        h, target, ignored = motion.examples(selected)
        raw = motion.fit(h, target)
        digest = hashlib.sha256(raw).hexdigest()
        dest = root/('motion-'+digest+'.npz')
        if not dest.exists():
            install(dest,raw)
        cycle.check(not dest.is_symlink() and cycle.digest(dest)==digest, 'changed model')
        stages.append((raw,dict(trainingSeconds=round(len(selected)/motion.HZ,2),
                                trainWindows=len(target), excludedAtCuts=ignored, modelSha256=digest)))
    cycle.check(len(stages)>0, 'no eligible checkpoints')
    test, _ = motion.extract(source_file(root,TEST,fetch), motion.TEST_SECONDS, PINS[TEST],exclude=PINS[TRAIN])
    for raw, report in stages:
        report['validation'] = motion.evaluate(raw,test)
    return dict(schema=VERSION, trainingSource=TRAIN, validationSource=TEST,
                checkpoints=[r for _,r in stages], independentGroundTruth=False, scoreEligible=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', choices=['plan','replay','learn'],default='plan')
    parser.add_argument('--root',type=Path)
    parser.add_argument('--source', choices=sorted(PINS))
    parser.add_argument('--authorized',action='store_true',help='processing rights, plus training rights for learn')
    parser.add_argument('--fetch',action='store_true',help='allow original PLAI download when absent')
    a = parser.parse_args()
    try:
        config = plan()
        if a.action=='plan':
            print(json.dumps(config))
            return
        if not a.authorized or a.root is None or (a.action=='replay') != bool(a.source):
            parser.error('require --authorized --root and, only for replay, --source')
        with locked(a.root) as root:
            if a.action=='learn':
                result = learn(root,a.fetch)
            else:
                result = blind(source_file(root,a.source,a.fetch),root,a.source)
        print(json.dumps(result,allow_nan=False))
    except (ValueError,OSError) as exc:
        parser.exit(2,(str(exc) if isinstance(exc,ValueError) else 'private cache or media error')+'\n')


if __name__=='__main__':
    main()
