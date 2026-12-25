"""Advance one private training series. Re-run on a Linux worker with durable storage."""
import argparse
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from . import plai_cycle as cycle, plai_handoff as handoff, worker
from .plai_cycle import check


@contextmanager
def exclusive(root):
    import fcntl
    with (root/'plai-cycle.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def status(job):
    cmd = ['kaggle','kernels','status',cycle.OWNER+'/'+job]
    result = subprocess.run(cmd,capture_output=True,timeout=45,stdin=subprocess.DEVNULL)
    if result.returncode:
        return 'unknown'
    words = result.stdout.decode('utf-8','replace').lower()
    # CLI versions differ in whether they print KernelWorkerStatus.COMPLETE or "complete".
    values = set(re.findall(r'\b(complete|running|queued|pending|cancelled|error|failed)\b',words))
    return values.pop() if len(values) == 1 else 'unknown'


def read(path):
    return json.loads(path.read_bytes())


def advance(root, trainer, rules, duration):
    source, identity = rules['source'], rules['videoSha256']
    request = cycle.plan(trainer, source, identity)
    parent_metrics = None
    done = 0
    limit = rules['through_s']
    check(type(limit) is int and request['start'] < limit <= duration and limit%cycle.STEP == 0,
          'bad series bound')
    check(type(rules['reserved_bytes']) is int and rules['reserved_bytes'] > 0, 'missing reservation')
    while request['end'] <= limit:
        job = cycle.name(request)
        result = root/'steps'/job
        info = dict(job=job, completed=done, start=request['start'], end=request['end'],
                    scoreEligible=False, productionEligible=False)
        marker = root/(job+'.submitted')
        if (result/'modal.json').is_file():
            # Verify the exact pair again before using it even if another worker wrote it.
            report = handoff.run(job,root,result)
            receipt = read(result/'receipt.json')
            check(receipt['request']==request and receipt['poseSha256']==rules['poseSha256'],
                  'different lineage or pose')
            check(marker.is_file() and receipt['sourceSha256'] == marker.read_text().strip()
                  and cycle.sha(receipt['sourceSha256']), 'unverified source package')
            check(receipt['parentSha256'] == request['parentSha256'], 'wrong starting weights')
            expected = parent_metrics or receipt['baselineV3']
            for k in trainer.EVAL_SHA:
                check(all(receipt['before'][k][m] == expected[k][m] for m in cycle.METRICS),
                      'starting predictions differ from accepted parent')
            request = cycle.plan(trainer,source,identity,receipt,report)
            parent_metrics = receipt['after']
            done += 1
            continue
        permit = dict(rules,requestSha256=cycle.fingerprint(request))
        cycle.validate_permit(permit, request)
        check(worker.budget(root)['status']=='verified','quota expired or unverified')
        if marker.exists():
            # An ambiguous response is never permission to submit a duplicate.
            stage = status(job)
            if stage != 'complete':
                return dict(info,status=stage)
            handoff.run(job,root,result)
            check((result/'modal.json').is_file(),'handoff incomplete')
            continue
        check(shutil.which('kaggle') and importlib.util.find_spec('modal'),
              'Kaggle CLI and Modal SDK required')
        with tempfile.TemporaryDirectory(dir=root) as work:
            folder = Path(work)/'kernel'
            prepared = cycle.build(folder,request,permit)
            cycle.submit(folder,prepared,permit,root)
        return dict(info,status='submitted')
    return dict(status='series_complete',completed=done,nextStart=request['start'],
                lastCandidateSha256=request['parentSha256'],scoreEligible=False,productionEligible=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--poll',type=int,default=0,help='seconds, 0 means advance once')
    parser.add_argument('--max-polls',type=int,default=1)
    parser.add_argument('--execute',action='store_true',required=True)
    args = parser.parse_args()
    if not (1 <= args.max_polls <= 480 and (args.max_polls == 1 or args.poll >= 60)):
        parser.error('choose 1..480 checks with at least 60 s between them')
    root = args.root.resolve(strict=True)
    check(not root.is_relative_to(cycle.ROOT),'a private controller directory is required')
    trainer = cycle._trainer()
    rows = read(cycle.ROOT/'research/plai-cloud-dec24/scoreboard-screen/screen.json')
    lengths = {r['video']:r['duration'] for r in rows}
    for i in range(args.max_polls):
        if i:
            time.sleep(args.poll)
        with exclusive(root):
            # Re-read authorization at each iteration so withdrawal stops new operations.
            rules = read(root/'series.json')
            duration = lengths[cycle.VK+rules['source']+'.mp4']
            progress = advance(root,trainer,rules,duration)
        print(json.dumps(progress),flush=True)
        if progress['status'] not in ('submitted','running','queued','pending'):
            break


if __name__=='__main__':
    main()
