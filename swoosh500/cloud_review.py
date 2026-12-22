"""Import anonymous integration measurements, never remote video or model files."""
import argparse
import contextlib
import json
import math
from pathlib import Path
import re
import subprocess

from . import worker

REPO = 'Fikratius/point-review-benchmark'
SPLITS = ('train','validation')
METRICS = ('before','visual_only','after')


def _require(ok):
    if not ok:
        raise ValueError('inconsistent or incomplete external benchmark')


def _number(value, minimum=0):
    _require(type(value) in (float,int) and math.isfinite(value) and value>=minimum)
    return value


def _integer(value, minimum=0):
    _require(type(value) is int and value>=minimum)
    return value


def summarize(run, events, expected_sha):
    _require(run['repository']['full_name']==REPO and run['repository']['private'] is False
             and run['head_branch']=='main' and run['event']=='workflow_dispatch'
             and run['actor']['login']==REPO.split('/')[0] and run['status']=='completed'
             and run['path']=='.github/workflows/test.yml'
             and re.fullmatch('[a-f0-9]{40}',expected_sha) and run['head_sha']==expected_sha)
    report = dict(run_id=_integer(run['id'],1),attempt=_integer(run['run_attempt'],1),
                  sha=expected_sha,source='cloud_integration',status='incomplete',
                  promoted=False,full_matches=0,human_labels=0,
                  link=f"https://github.com/{REPO}/actions/runs/{run['id']}",samples={})
    comparisons = []
    for row in events:
        stage = row['stage']
        if stage == 'stop':
            reason = row.get('reason','')
            report['reason'] = reason if re.fullmatch('[A-Za-z0-9_]{1,60}',reason) else 'unknown'
        elif stage in ('transfer','decode'):
            split = row['split']
            _require(split in SPLITS)
            item = report['samples'].setdefault(split,{})
            if stage=='transfer':
                _require(not item)
                item['bytes'] = _integer(row['received_bytes'],1)
            else:
                _require('bytes' in item and 'frames' not in item)
                item.update(frames=_integer(row['frames'],30),fps=_number(row['fps'],1),
                            disputes=_integer(row['disputes']),
                            windows=_integer(row['windows_with_dispute']))
        elif stage=='comparison':
            comparisons.append(row)
    if run['conclusion']!='success':
        report['reason'] = report.get('reason','integration_failed')
        return report
    _require(len(comparisons)==1 and 'reason' not in report and
             all('frames' in report['samples'].get(s,{}) for s in SPLITS))
    result = comparisons[0]
    _require(result['promoted'] is False and result['method']=='gap-association-v1'
             and result['label']=='bidirectional_flow_proxy'
             and result['train']==report['samples']['train']['disputes']>=24
             and result['parameters']==12 and result['masked_frames']==2
             and result['width']==480 and result['tolerance_px']==3)
    n = report['samples']['validation']['disputes']
    _require(n>=12 and report['samples']['validation']['windows']>=5)
    scores = {}
    for key in METRICS:
        item = result[key]
        _require(item['n']==n and _integer(item['correct'])<=n)
        scores[key] = dict(correct=item['correct'],n=n,mean_px=_number(item['mean_px']),
                           median_px=_number(item['median_px']))
    base,appearance,candidate = (scores[k]['correct'] for k in METRICS)
    _require(base+appearance==n and
             candidate==base+_integer(result['fixed_motion'])-_integer(result['broke_motion']))
    report.update(status='measured',method=result['method'],label=result['label'],scores=scores,
                  change_pp=round(100*(candidate-base)/n,2),
                  decision='investigate' if candidate>max(base,appearance) else 'reject')
    return report


def _gh(*args):
    return subprocess.run(['gh',*args],check=True,capture_output=True,timeout=60).stdout.decode()


def import_run(db, run_id, expected_sha):
    run_id = _integer(run_id,1)
    run = json.loads(_gh('api',f'repos/{REPO}/actions/runs/{run_id}'))
    _require(run['id']==run_id)
    logs = _gh('run','view',str(run_id),'--repo',REPO,'--attempt',str(run['run_attempt']),'--log')
    events = []
    for line in logs.splitlines():
        if '\tVerify authorized sample\t' in line and '"stage":' in line:
            events.append(json.loads(line[line.index('{'):]))
    report = summarize(run,events,expected_sha)
    with db:
        db.execute('INSERT OR IGNORE INTO cloud_reviews VALUES(?,?,?)',
                   (run_id,report['attempt'],json.dumps(report,allow_nan=False)))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('run',type=int)
    parser.add_argument('sha')
    args=parser.parse_args()
    with contextlib.closing(worker.init(args.root)) as db:
        print(json.dumps(import_run(db,args.run,args.sha),indent=2))


if __name__=='__main__':
    main()
