"""Preview or screen one bounded PLAI batch on an existing private worker.

Without --execute, read the current snapshot only. Execution refreshes metadata,
freezes the first eligible batch and never fills a skipped slot with another job.
This produces private review tasks. It does not train, publish or score.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time

from . import catalog, plai_backlog, plai_repeat, worker


def _remaining(db, root, policy):
    if worker.budget(root) != policy:
        return 'quota_changed'
    day = time.strftime('%Y-%m-%d', time.gmtime())
    used = db.execute('SELECT jobs,reserved_bytes FROM usage WHERE day=?', (day,)).fetchone()
    jobs, reserved = used or (0, 0)
    if jobs >= policy['limit_jobs'] or reserved >= policy['limit_bytes']:
        return 'quota_exhausted'


def _run(db, root, policy, size, history, report):
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA foreign_keys=ON')
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {'sources', 'recordings', 'jobs', 'grants', 'match_split', 'receipts', 'usage',
            'review_tasks', 'stages'} <= tables:
        raise ValueError('existing initialized worker required')
    reason = _remaining(db, root, policy)
    if reason:
        return dict(report, status='waiting', reason=reason)
    worker.sync(db, root)
    queue = plai_backlog._queue(root, db, history, size)
    if not queue['batches']:
        return dict(report, status='idle', excluded=queue['excluded'])
    batch = queue['batches'][0]
    report['planned'] = len(batch)
    for row in batch:
        reason = _remaining(db, root, policy)
        if reason:
            report['reason'] = reason
            break
        # Owners can revoke an asset or change the group between two media reads.
        # Compare the complete planned identity and recheck the archive exclusions.
        current = plai_backlog._queue(root, db, history, size)['batches']
        job = catalog.claim(db, only=row['jobId']) if current and row in current[0] else None
        if not job:
            report['results'].append(dict(id=row['id'], status='skipped'))
            continue
        # The worker reserves the current size atomically. An oversized item
        # may wait while another item in this same bounded batch still fits.
        result = worker._run_job(db, root, policy, job)
        entry = dict(id=row['id'], status=result['status'])
        if result['status'] == 'done':
            report['completed'] += 1
            entry['reviewTasks'] = len(result['tasks'])
        elif result.get('reason'):
            entry['reason'] = result['reason']
        report['results'].append(entry)
    status = 'done' if report['completed'] == len(batch) else 'partial'
    return dict(report, status='waiting' if not report['results'] else status)


def run(root, batch_size=4, *, execute=False):
    if execute is not True:
        return plai_backlog.backlog(root, batch_size)
    if type(batch_size) is not int or not 1 <= batch_size <= 1000:
        raise ValueError('batch size must be between 1 and 1000')
    root = Path(root).resolve(strict=True)
    dbfile = root / 'state.sqlite'
    if (root.is_relative_to(Path(__file__).resolve().parents[1]) or not dbfile.is_file()
            or any((root / f).is_symlink() for f in ('state.sqlite', 'quota.json', 'plai-cycle.lock'))
            or any(not p.is_dir() or p.is_symlink() for p in
                   (root / name for name in ('scratch', 'media', 'manifests', 'signals')))):
        raise ValueError('existing private worker directory required')
    report = dict(schema='swoosh-plai-batch-v1', planned=0, completed=0, results=[],
                  trainingPerformed=False, productionEligible=False, scoreEligible=False)
    policy = worker.budget(root)
    if policy['status'] != 'verified':
        return dict(report, status='waiting', reason=policy['reason'])
    with plai_repeat.exclusive(root):
        with closing(sqlite3.connect(dbfile.as_uri() + '?mode=rw', uri=True, timeout=15)) as db:
            return _run(db, root, policy, batch_size, plai_backlog.archive(), report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(args.root, args.batch_size, execute=args.execute), indent=2))
    except BlockingIOError:
        parser.error('private worker is already locked')
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error('unable to process private worker state: ' + type(exc).__name__)


if __name__ == '__main__':
    main()
