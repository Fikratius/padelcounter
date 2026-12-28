"""Plan the next four-camera experiment offline. No schedule or job is changed.

Run python -m swoosh500.plai_rig_split to print the roster. The 6/2/2 split
applies to the visual detector only. Existing supervised outcome labels belong
to three sources. The test pair is reserved prospectively, not pristine.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
HISTORY = HERE.parent/'research/plai-cloud-dec24'
TRAIN = ('456242152', '456242154', '456242164', '456242208', '456242219', '456242232')
VALIDATION = ('456242234', '456242455')
TEST = ('456242190', '456242681')
DEVELOPMENT = ('456242164', '456242219')
SUPERVISED = ('456242152', '456242154', '456242232')
ROLES = {'train': TRAIN, 'validation': VALIDATION, 'test': TEST}


def _assignment(path, key):
    """Inspect metadata without importing the scheduler, a provider or ML code."""
    node, = [a.value for a in ast.parse(path.read_bytes()).body
             if isinstance(a, ast.Assign) and len(a.targets) == 1
             and getattr(a.targets[0], 'id', None) == key]
    return node


def _literal(path, key):
    return ast.literal_eval(_assignment(path, key))


def _originals():
    path = HERE/'plai_silent.py'
    daily = _literal(path, 'TRAIN')
    daily_eval = _literal(path, 'TEST')
    pins = _assignment(path, 'PINS')
    expected = [f'TRAIN[{i}]' for i in range(len(daily))] + ['TEST']
    if not isinstance(pins, ast.Dict) or [ast.unparse(k) for k in pins.keys] != expected:
        raise ValueError('Unexpected original pin layout')
    return dict(zip((*daily, daily_eval), map(ast.literal_eval, pins.values))), daily, daily_eval


def _digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def manifest():
    from .plai_inventory import TEN
    pins_by_id, daily, daily_eval = _originals()

    ids = TRAIN + VALIDATION + TEST
    trainer = HISTORY/'resume-v3/resume.py'
    prefix = _literal(trainer, 'PREFIX')
    controls = _literal(trainer, 'EVAL_SHA')
    v3 = HISTORY/'extended-learning/v3'
    history = json.loads((v3/'comparison.json').read_bytes())
    previous = json.loads((HISTORY/'results/swoosh-twin-shadow-recall/comparison.json').read_bytes())
    batch = json.loads((HISTORY/'results/six-batch.json').read_bytes())
    exported = {q['match_id']: q['sha256'] for q in batch}
    names = lambda group: {'plai-'+s for s in group}
    if (len(set(ids)) != 10 or set(ids) != set(TEN)
            or set(prefix) != names(TRAIN) or set(history['train_matches']) != names(TRAIN)
            or history['holdout'] != 'plai-'+VALIDATION[1]
            or previous['holdout'] != 'plai-'+TEST[0]
            or _literal(trainer, 'RESERVED') != names(TEST)
            or set(controls) != names(VALIDATION) or len(batch) != len(exported)
            or any(exported.get(k) != v for k, v in controls.items())
            or _digest(v3/'v3-shadow-ball.pt') != _literal(trainer, 'V3_SHA')
            or _literal(HERE/'plai_live_fit.py', 'SOURCES') != SUPERVISED
            or set(pins_by_id) != set(TRAIN) or set(daily) != set(TRAIN)-{daily_eval}
            or daily_eval != DEVELOPMENT[1] or set(DEVELOPMENT) & set(SUPERVISED)):
        raise ValueError('Archived split or control provenance changed')
    pins = [pins_by_id[k][0] for k in TRAIN]
    if (len(set(pins)) != 6 or set(pins) & set(exported.values())
            or not all(re.fullmatch('[0-9a-f]{64}', v) for v in pins+list(exported.values()))
            or any(prefix['plai-'+k] != (60 if k == daily_eval else pins_by_id[k][2]) for k in TRAIN)):
        raise ValueError('Invalid video pins or training prefixes')
    rows = []
    for role, sources in ROLES.items():
        for key in sources:
            match = 'plai-'+key
            rows.append(dict(source=key, role=role, developmentReplay=key in DEVELOPMENT,
                             winnerTraining=key in SUPERVISED, dailyTraining=key in daily,
                             skipVisualPrefixSeconds=prefix.get(match),
                             originalVideoSha256=pins_by_id[key][0] if key in pins_by_id else None,
                             controlExportSha256=controls.get(match)))
    return dict(schema='plai-rig-split-v1', rows=rows, cpuOnly=True, maxChargeUsd=0,
                paidFallback=False, audioUsed=False, cameras=4, requireMaskedVideo=True,
                submitted=False, schedulerChanged=False, trainingPerformed=False,
                independentTest=False, scoreEligible=False, verifiedOriginals=0,
                notes=['164 and 219 were used for development and historical detector training.',
                       '234 and 455 were used for prior threshold checks. Export hashes are not video pins.',
                       '190 was an earlier detector holdout. 681 was screened and exported.',
                       'All ten were screened. Four original video hashes are absent.',
                       'Only use a frozen model on the prospective test pair. No tuning on these results.'])


def verify_training_video(video, source, *, winner=False):
    """Check the requested use against the split and the bytes, never the filename."""
    row = next((r for r in manifest()['rows'] if r['source'] == source), None)
    if not row or row['role'] != 'train' or (winner and not row['winnerTraining']):
        raise ValueError('Outside the requested training split')
    if _digest(Path(video)) != row['originalVideoSha256']:
        raise ValueError('Unexpected original video')
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(manifest(), indent=2))
