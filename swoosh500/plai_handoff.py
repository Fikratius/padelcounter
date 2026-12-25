"""Fetch one completed private Kaggle step and check its weights on Modal. Launches validation only."""
import argparse
from contextlib import closing
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from . import catalog, plai_cycle as cycle, plai_modal_check as audit, worker
from .plai_cycle import check

JOB = re.compile(r'swoosh-plai-456242(?:152|154|164|208|219|232)-[1-9][0-9]{0,7}-[0-9a-f]{10}')
FILES = {'receipt.json', 'candidate.pt'}
TRANSFER = 5 * audit.MIB  # <= 3 MiB download, <= 2 MiB upload
FETCH_TIMEOUT = 90


def _verify(folder, job):
    receipt = json.loads(audit._file(folder, 'receipt.json', 1).read_bytes())
    request = receipt['request']
    check(receipt['schema'] == request['schema'] == cycle.SCHEMA and
          receipt['id'] == job == cycle.name(request), 'receipt does not identify requested job')
    check(receipt['trainingPerformed'] is True and receipt['synthetic'] is False and
          receipt['scoreEligible'] is False and receipt['productionEligible'] is False,
          'ineligible training receipt')
    data = audit._file(folder, 'candidate.pt', 2).read_bytes()
    check(receipt['candidateSha256'] == hashlib.sha256(data).hexdigest(), 'candidate SHA256 mismatch')
    return receipt, data


def _fetch(cli, job, out):
    # Publish both artifacts together. A failed download never becomes a cache hit.
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / 'pair'
        stage.mkdir(mode=0o700)
        cmd = [cli, 'kernels', 'output', cycle.OWNER + '/' + job, '--path', str(stage.resolve()),
               '--file-pattern', r'^(candidate\.pt|receipt\.json)$']
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=FETCH_TIMEOUT)
        check(p.returncode == 0, 'Kaggle output unavailable')
        # Some CLI versions also write a kernel log. Keep it out of the cache.
        log = stage/(job + '.log')
        if log.is_file() and not log.is_symlink():
            log.unlink()
        check({p.name for p in stage.iterdir()} == FILES, 'unexpected Kaggle outputs')
        result = _verify(stage, job)
        stage.rename(out)
        return result


def _policy(root, seconds):
    policy = worker.budget(root)
    if policy['status'] != 'verified' or policy['expires'] <= time.time() + seconds:
        raise PermissionError('verified zero-cost quota missing or expires too soon')
    return policy


def _reserve(root, policy):
    # Leave room for the second reservation by audit.run(), which rechecks quota.
    with closing(catalog.connect(root / 'state.sqlite')) as db:
        reduced = dict(policy, limit_jobs=policy['limit_jobs']-1,
                       limit_bytes=policy['limit_bytes']-audit.RESERVATION)
        if not worker.reserve(db, dict(id=None, lease=None), reduced, TRANSFER):
            raise PermissionError('insufficient budget for handoff and validation')


def _report(report, receipt):
    check(report['schema'] == 'swoosh-plai-modal-check-v1' and
          report['candidateSha256'] == receipt['candidateSha256'] and
          report['threshold'] == .5 and report['scoreEligible'] is False and
          report['productionEligible'] is False and report['trainingPerformed'] is False,
          'wrong Modal report')
    pins = receipt['request']['controls']
    check(set(pins) == {'plai-456242234', 'plai-456242455'} and
          all(report['sources'][k[5:]]['sha256'] == v for k, v in pins.items()),
          'control exports changed')
    return report


def run(job, root, out):
    check(JOB.fullmatch(job), 'invalid PLAI job')
    check(not out.is_symlink() and (not out.exists() or out.is_dir()), 'invalid work directory')
    existing = {p.name for p in out.iterdir()} if out.exists() else set()
    check(existing in (set(), FILES, FILES | {'modal.json'}), 'use a dedicated handoff directory')
    if existing:
        receipt, data = _verify(out, job)
        if 'modal.json' in existing:
            return _report(json.loads(audit._file(out, 'modal.json', 1).read_bytes()), receipt)

    policy = _policy(root, 300)
    cli = shutil.which('kaggle') if not existing else None
    check(existing or cli, 'Kaggle CLI required')
    import modal
    out.parent.mkdir(parents=True, exist_ok=True)
    _reserve(root, policy)
    volume = modal.Volume.from_name('swoosh-results', create_if_missing=False)
    names = {Path(f.path).name for f in volume.listdir('/shadow-audit', recursive=False)}
    check({audit.BASELINE, '456242234.npz', '456242455.npz'} <= names, 'missing Modal controls')
    if not existing:
        _policy(root, FETCH_TIMEOUT + audit.TIMEOUT)
        receipt, data = _fetch(cli, job, out)
    sha = receipt['candidateSha256']
    filename = sha + '.pt'
    if filename not in names:
        _policy(root, audit.TIMEOUT)
        with volume.batch_upload(force=False) as batch:
            batch.put_file(io.BytesIO(data), '/shadow-audit/' + filename)
    # Existing files are never overwritten. The remote checker verifies their bytes.
    report = _report(audit.run(root, filename, sha), receipt)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / 'modal.json'
        staged.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        (out / 'modal.json').hardlink_to(staged)
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--job', required=True)
    cli.add_argument('--quota-dir', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    a = cli.parse_args(argv)
    try:
        report = run(a.job, a.quota_dir, a.out)
    except Exception as exc:
        # Provider errors can contain account identifiers and authenticated URLs.
        cli.error('handoff failed (' + type(exc).__name__ + '), check quota, inputs and provider status')
    print(json.dumps(dict(job=a.job, candidateSha256=report['candidateSha256'],
                          result=str(a.out / 'modal.json'), scoreEligible=False)))


if __name__ == '__main__':
    main()
