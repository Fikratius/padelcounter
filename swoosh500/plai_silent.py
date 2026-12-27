"""Private CPU cycle. No tokens, accelerators, raw media exports or model promotion."""
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from benchmark.plai_blind.replay import save, sha
from benchmark.plai_crossfit import motion
from benchmark.plai_flow.__main__ import replay_pair
from benchmark.plai_flow import learned
from benchmark.plai_input.intake import private_path

# Original Kaggle Ten V3 inventory. Keep 190/681 in reserve and 234/455 untouched.
TEST = '456242219'
TRAIN = ('456242152', '456242154', '456242164', '456242208', '456242232')
PINS = {
    TRAIN[0]: ('0b538471853d0deb6719af6bcadceb0dab3d3cfb4ff6c26aeb32114b69e6c401', 2443.769, 60),
    TRAIN[1]: ('f2bca8137db6aa2194895618160e3eeb4be65495221bf7f34799d76e659dfcc4', 8178, 600),
    TRAIN[2]: ('26160195b6f8a5269257907ca315a4f435ba5e31b5862c45e557b26d143fbf03', 6661, 600),
    TRAIN[3]: ('3c5cae27c74a89382c6c2fe1be2bb8b05d3878fbe59f332c8ea888844ec86844', 7398, 600),
    TRAIN[4]: ('b65c9f59b2fd35459f65dc7e0fce92ad50a35165cb9585802fdbcc2077fe1ebc', 10936, 60),
    TEST: ('4c876f5263ac353c921136c7cb80b699bf52a72791cea74e8c4180b5bd041086', 2781.503, 0)
}
VK = '-227334855_'


def log(stage, **info):
    print(stage, json.dumps(info, allow_nan=False), flush=True)


def roster(day):
    """One new VK refresh per day. Expand one round, then rotate a second source."""
    if day < 0:
        raise ValueError('invalid day')
    fresh = TRAIN[day % len(TRAIN)]
    cohort = TRAIN[:day+1] if day < len(TRAIN) else (fresh, TRAIN[(day+1) % len(TRAIN)])
    return fresh, cohort


def fetch(source, tmp):
    if source not in TRAIN:
        raise ValueError('not a training source')
    path = tmp/(source+'.mp4')
    opts = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                        '--no-cache-dir', '-q', 'yt-dlp==2026.12.12'], check=True, timeout=120, **opts)
        subprocess.run([sys.executable, '-m', 'yt_dlp', '--ignore-config', '--no-playlist',
                        '--no-progress', '--socket-timeout', '20', '--retries', '1',
                        '--max-filesize', '1800M', '-f', 'url1080', '-o', str(path),
                        'https://vkvideo.ru/video'+VK+source], check=True, timeout=600, **opts)
    except (subprocess.SubprocessError, OSError):
        return None
    return path if path.is_file() and sha(path) == PINS[source][0] else None


def archived(root, source):
    if source not in PINS:
        raise ValueError('unapproved source')
    matches = list(root.rglob(VK+source+'.mp4'))
    if len(matches) != 1 or not matches[0].resolve().is_relative_to(root.resolve()):
        raise ValueError('missing or ambiguous private Ten V3 input '+source)
    return matches[0]


def learn(parts, out):
    # Build separate examples before concatenation. No targets may span recordings.
    if not parts or set(parts)-set(TRAIN):
        raise ValueError('invalid training cohort')
    batches = [motion.examples(series) for series in parts.values()]
    h, y = (np.concatenate([b[i] for b in batches]) for i in (0,1))
    raw = motion.fit(h,y)
    # Robust alternative for a sparse, zero-heavy target: estimate the conditional
    # median given the previous and most recent second's active frame counts.
    index = bins(h)
    med = np.array([np.median(y[index==k]) if (index==k).sum()>=12 else (k%7)/6
                    for k in range(49)])
    with (out/'motion.npz').open('xb') as f:
        f.write(raw)
    save(dict(version='motion-median-v1', table=med.tolist()), out/'median.json')
    log('TRAINED', sources=list(parts), windows=len(h), model=hashlib.sha256(raw).hexdigest())
    return raw, med, len(h)


def bins(h):
    if motion.HZ != 6:
        raise ValueError('expected six frames per second')
    counts = motion.active(h).reshape(len(h), 2, 6).sum(axis=-1)
    return 7*counts[:,0]+counts[:,1]


def run(inputs, output, day, refresh=False, *, native=False):
    if type(native) is not bool:
        raise ValueError('native must be a boolean')
    inputs = private_path(inputs)
    out = private_path(output)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    fresh, cohort = roster(day)
    log('PLAN', day=day, refresh=fresh if refresh else None, cohort=cohort, evaluation=TEST)
    evaluation = archived(inputs, TEST)
    origin = {}
    parts = {}
    with tempfile.TemporaryDirectory() as tmp:
        new = fetch(fresh, Path(tmp)) if refresh else None
        for source in cohort:
            path = new if source==fresh and new else archived(inputs, source)
            origin[source] = 'VK' if path == new else 'Ten V3'
            digest, seconds, skip = PINS[source]
            log('DECODE', source=source, via=origin[source], skip=skip)
            parts[source], _ = motion.extract(path, seconds, digest, skip=skip, exclude=PINS[TEST][0])
    raw, med, n = learn(parts, out)
    # Freeze the learned boundary state before evaluation. Store all its parameters.
    model = learned.fit(parts)
    save(dict(version='plai-motion-hmm-v1', parameters=model, sources=list(parts),
              fingerprint=learned.fingerprint(model)), out/'boundaries.json')
    log('FROZEN', fingerprint=learned.fingerprint(model))
    test, _ = motion.extract(evaluation, PINS[TEST][1], PINS[TEST][0])
    # Both methods use the same provisional rules and the same WPT side model.
    docs = replay_pair(evaluation, dict(format='golden', setsToWin=2), PINS[TEST][0], parts, test)
    if docs[1]['boundaryModelSha256'] != learned.fingerprint(model):
        raise ValueError('boundary model changed during evaluation')
    forecasts, predictions = {}, {}
    for doc in docs:
        file = out/(doc['method']+'.json')
        seal = save(doc, file)
        forecasts[file] = seal
        points = doc['points']
        first = next((p for p in points if p['team'] is None), None)
        summary = dict(sha256=seal, seconds=doc['duration'], samples=doc['samples'],
                       candidates=len(points), votes=sum(p['side'] is not None for p in points),
                       cuts=len(doc['cuts']), openTail=doc['openTail'], score=doc['projectedFromZero'],
                       firstUnknown=first, audioUsed=doc['audioUsed'], overlayMasked=doc['overlayMasked'],
                       scoreCertified=False)
        predictions[doc['method']] = summary
        log('SEALED', method=doc['method'], **summary)
    h, y, _ = motion.examples(test)
    metrics = motion.evaluate(raw, test)
    metrics['conditionalMedian'] = motion.metrics(y,med[bins(h)])
    log('MOTION', **metrics)
    # Complete every blind method before the first review crop is decoded.
    if native:
        from swoosh500.plai_score import process
        manifest = process(evaluation, out/'native', dict(format='golden', setsToWin=2), transfer=True)
        pairs = []
        names = list(manifest['forecasts'])
        if names not in (['rally','transfer','extended'],['rally','transfer','extended','partners','position']):
            raise ValueError('unexpected native methods')
        for name in names:
            file = out/'native'/(name+'.json')
            seal = manifest['forecasts'][name]['predictionSha256']
            if sha(file) != seal:
                raise ValueError('native forecast seal mismatch')
            log('SEALED', method=name, sha256=seal)
            pairs.append((file,seal))

    # These post-seal diagnostics are never used for training or selection.
    if native:
        from benchmark.plai_review.referee import review
        details = review(evaluation, pairs, include_dim=True)
    from benchmark.plai_review.audit import audit_many
    timing = dict(zip(predictions, audit_many(evaluation, forecasts, TEST), strict=True))
    for name, check in timing.items():
        log('CHECK', method=name, **check)
    report = dict(schema='plai-silent-cycle-v2', day=day, sources=origin, refreshed=bool(new),
                  trainWindows=n, test=TEST, motion=metrics, blind=predictions, review=timing,
                  motionModelSha256=sha(out/'motion.npz'), medianSha256=sha(out/'median.json'),
                  promoted=False, provider='kaggle', independentReference=False)
    if native:
        report['native'] = dict(manifest=manifest, review=details)
    save(report, out/'summary.json')
    return report


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', action='store_true', help='also run the full-frame rally referee')
    parser.add_argument('--inputs', type=Path, help='private local Ten V3 folder (no downloads)')
    parser.add_argument('--output', type=Path, help='new private output directory')
    parser.add_argument('--day', type=int, help='day index for an offline replay')
    args = parser.parse_args(argv)
    if (args.inputs is None) != (args.output is None):
        parser.error('local mode requires both --inputs and --output')
    if args.day is not None and (args.inputs is None or args.day < 0):
        parser.error('use a nonnegative --day with local inputs')
    # Day zero is 27 Dec in Dubai. Make a new output only in a clean private job.
    now = datetime.now(timezone(timedelta(hours=4))).date()
    day = (now-now.replace(year=2026, month=12, day=27)).days
    if args.inputs is not None:
        return run(args.inputs, args.output, args.day if args.day is not None else max(0, day),
                   refresh=False, native=args.native)
    return run(Path('/kaggle/input'), Path('/kaggle/working/silent'), max(0, day),
               refresh=True, native=args.native)


if __name__ == '__main__':
    main()
