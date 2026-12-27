"""Test the feasibility of every unresolved side assignment. Never fill a scorecard."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

from benchmark.plai_blind.replay import project
from benchmark.plai_blind.verify import _validate, score_progress
from benchmark.plai_input.intake import private_path


def possibilities(points, rules):
    """Each recorded window counts once. Invalid, early and incomplete paths stay visible."""
    unknown = [i for i,p in enumerate(points) if p['side'] is None]
    if any(p['side'] not in ('near','far',None) for p in points):
        raise ValueError('invalid court side')
    if len(unknown)>12 or (1<<len(unknown))*len(points)>1_000_000:
        raise ValueError('too many assignments for an exhaustive check')
    counts = dict(earlyEnd=0, exactEnd=0, unfinished=0)
    for sides in itertools.product(('near','far'),repeat=len(unknown)):
        windows = [dict(side=p['side'],t=p['t']) for p in points]
        for i,side in zip(unknown,sides,strict=True):
            windows[i]['side'] = side
        history = project(windows,rules,[])
        result = score_progress(history,rules)
        if result['blockedBy']:
            if result['blockedBy']['reason']!='after_match_end':
                raise ValueError('unresolved side')
            counts['earlyEnd'] += 1
        elif result['finished']:
            counts['exactEnd'] += 1
        else:
            counts['unfinished'] += 1
    return dict(unknown=len(unknown), assignments=sum(counts.values()), **counts)


def assess(raw,expected):
    if hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError('forecast digest mismatch')
    doc = json.loads(raw)
    _validate(doc,'prediction')
    if (doc.get('method')!='plai-joint-v1' or doc.get('audioUsed') is not False
            or doc.get('overlayMasked') is not True or doc.get('manual') is not False
            or doc.get('referenceProvided') is not False or doc.get('continuous') is not True
            or doc.get('cuts')!=[] or doc.get('flight',{}).get('openTail') is not False):
        raise ValueError('requires continuous masked recording with closed windows')
    if doc['rules']['setsToWin']!=2:
        raise ValueError('expected two sets to win')
    alternatives = {fmt:possibilities(doc['points'],dict(format=fmt,setsToWin=2))
                    for fmt in ('golden','advantage')}
    return dict(predictionSha256=expected, windows=len(doc['points']), assumptions=alternatives,
                noMissingOrExtraWindowsAssumed=True, scoreCertified=False)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('prediction',type=Path)
    p.add_argument('--sha256',required=True)
    args = p.parse_args()
    print(json.dumps(assess(private_path(args.prediction).read_bytes(),args.sha256)))
