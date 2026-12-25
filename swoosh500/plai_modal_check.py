"""Quota-gated, inference-only comparison on two frozen PLAI virtual-camera exports.

python -m swoosh500.plai_modal_check --quota-dir DIR --candidate NAME.pt --sha256 HEX
Inputs must already exist on swoosh-results/shadow-audit. No video or training data is sent.
"""
import argparse
from contextlib import closing
import importlib.util
import io
import json
from pathlib import Path
import re
import tempfile
import time

TRAINER = 'research/plai-cloud-dec24/resume-v3/resume.py'
BASELINE = 'v3-shadow-ball.pt'
TIMEOUT = 180
MIB = 1024 * 1024
RESERVATION = 12 * MIB  # two exports up to 4 MiB and two checkpoints up to 2 MiB


def _trainer():
    path = Path(__file__).resolve().parents[1] / TRAINER
    spec = importlib.util.spec_from_file_location('plai_trainer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check_args(candidate, sha256):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,120}\.pt', candidate):
        raise ValueError('expected a checkpoint filename inside shadow-audit')
    if not re.fullmatch('[0-9a-f]{64}', sha256):
        raise ValueError('expected a lowercase SHA256')


def _file(root, name, mib):
    path = root / name
    if root.is_symlink() or path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= mib * MIB:
        raise ValueError('missing, linked or oversized input: ' + name)
    return path


def _holdout(trainer, path, sha):
    import numpy as np
    data = path.read_bytes()
    trainer.require(trainer.digest(data) == sha, 'evaluation SHA256 mismatch')
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        trainer.require(sorted(arrays.files) == ['index', 'patches', 'xy', 'y'], 'unexpected fields')
        x, y, idx, xy = (arrays[k] for k in ('patches', 'y', 'index', 'xy'))
    n = y.size
    trainer.require(x.dtype == np.uint8 and x.shape == (n, 3, 16, 16), 'bad patches')
    trainer.require(y.dtype == np.uint8 and y.shape == (n,) and
                    np.array_equal(np.unique(y), [0, 1]), 'expected two binary classes')
    trainer.require(idx.dtype == np.int32 and idx.shape == (n,) and (idx >= 0).all(), 'bad index')
    trainer.require(xy.dtype == np.float32 and xy.shape == (n, 2) and np.isfinite(xy).all()
                    and (xy >= 0).all(), 'bad xy')
    return trainer.torch.from_numpy(x), trainer.torch.from_numpy(y)


def validate(root, candidate, sha256):
    """Local and Modal use identical pinned inputs, threshold and BallNet preprocessing."""
    _check_args(candidate, sha256)
    trainer = _trainer()
    trainer.torch.set_num_threads(1)
    model = trainer.BallNet()
    reference = trainer.load_weights(_file(root, BASELINE, 2), trainer.V3_SHA)
    if candidate == BASELINE:
        trainer.require(sha256 == trainer.V3_SHA, 'weight SHA256 mismatch')
        state = reference
    else:
        state = trainer.load_weights(_file(root, candidate, 2), sha256)
    trainer.require(state.get('synthetic', False) is False and
                    state.get('productionEligible', False) is False, 'unsupported checkpoint')
    # A weight digest alone cannot prove how the producer trained it. Reject
    # explicit overlap if a producer includes its training source list.
    for field in ('training', 'trainMatches', 'train_matches', 'trainingSources'):
        if field in state:
            ids = json.dumps(state[field])
            trainer.require(not any(k.removeprefix('plai-') in ids or sha in ids
                                    for k, sha in trainer.EVAL_SHA.items()), 'holdout in training')
    if 'v3Sha256' in state:
        trainer.require(state['v3Sha256'] == trainer.V3_SHA, 'different V3 parent')
    # Only the two frozen archives enter evaluate(). No fitting or threshold selection.
    pins = {k.removeprefix('plai-'): v for k, v in trainer.EVAL_SHA.items()}
    evaluation = {k: _holdout(trainer, _file(root, k + '.npz', 4), v) for k, v in pins.items()}
    model.load_state_dict(reference['model'], strict=True)
    baseline = trainer.evaluate(model, evaluation)
    model.load_state_dict(state['model'], strict=True)
    current = trainer.evaluate(model, evaluation) if sha256 != trainer.V3_SHA else baseline
    sources = {k: dict(sha256=pins[k], candidate=current[k], baselineV3=baseline[k],
                       deltaF1=current[k]['f1'] - baseline[k]['f1']) for k in pins}
    return dict(schema='swoosh-plai-modal-check-v1', **trainer.FLAGS, trainingPerformed=False,
                candidateSha256=sha256, baselineSha256=trainer.V3_SHA, threshold=.5,
                source='reconstructed_virtual_pixels', metric='virtual_candidate_classification',
                trainingSplitIndependentlyVerified=False, sources=sources)


def _launch(modal, candidate, sha256, expires):
    app = modal.App('swoosh-plai-shadow-check')
    volume = modal.Volume.from_name('swoosh-results', create_if_missing=False)
    script = Path(__file__).resolve()
    image = (modal.Image.debian_slim(python_version='3.12')
             .pip_install('numpy==2.3.5')
             .pip_install('torch==2.6.0', index_url='https://download.pytorch.org/whl/cpu')
             .add_local_file(str(script.parents[1] / TRAINER), '/root/' + TRAINER)
             .add_local_file(str(script), '/root/check/plai_modal_check.py'))

    @app.function(image=image, serialized=True, volumes={'/results': volume},
                  cpu=1, memory=2048, timeout=TIMEOUT, max_containers=1, retries=0)
    def evaluate(name, expected, expiry):
        from check.plai_modal_check import validate, TIMEOUT
        from pathlib import Path
        import time
        if time.time() + TIMEOUT >= expiry:
            raise PermissionError('quota expired or insufficient time')
        return validate(Path('/results/shadow-audit'), name, expected)

    with app.run():
        return evaluate.remote(candidate, sha256, expires)


def run(root, candidate, sha256):
    from . import catalog, worker
    _check_args(candidate, sha256)
    policy = worker.budget(root)
    if policy['status'] != 'verified':
        raise PermissionError(policy['reason'])
    if policy['expires'] <= time.time() + TIMEOUT:
        raise PermissionError('quota expires too soon')
    import modal
    with closing(catalog.connect(root / 'state.sqlite')) as db:
        # No catalog job is leased for this one-off validation.
        if not worker.reserve(db, dict(id=None, lease=None), policy, RESERVATION):
            raise PermissionError('quota_exhausted')
    return _launch(modal, candidate, sha256, policy['expires'])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quota-dir', type=Path, required=True)
    p.add_argument('--candidate', required=True)
    p.add_argument('--sha256', required=True)
    p.add_argument('--result', type=Path)
    a = p.parse_args(argv)
    if a.result and (not a.result.parent.is_dir() or a.result.resolve() in
                     {(a.quota_dir / f).resolve() for f in ('quota.json', 'state.sqlite')}):
        p.error('invalid result destination')
    try:
        result = run(a.quota_dir, a.candidate, a.sha256)
        payload = json.dumps(result, indent=2, allow_nan=False)
        if a.result:
            with tempfile.NamedTemporaryFile(dir=a.result.parent, mode='w', delete=False) as f:
                tmp = Path(f.name)
            try:
                tmp.write_text(payload + '\n', encoding='utf-8')
                tmp.replace(a.result)
            finally:
                tmp.unlink(missing_ok=True)
        print(payload)
    except (ValueError, OSError, ImportError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
