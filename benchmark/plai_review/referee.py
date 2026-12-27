"""PLAI 219 private OCR comparison after every video-only forecast has been sealed.

Print aggregate coverage under both fixed row assignments. Neither mapping is
chosen here. A hash binds the forecast bytes, not the time they were produced.
"""
import argparse
import json
from pathlib import Path

from benchmark.plai_ball.scorecard import build
from benchmark.plai_blind.verify import _align
from swoosh500.plai_silent import PINS, TEST
from . import audit, point_audit

METHODS = ('plai-tempo-v1', 'plai-joint-v1', 'plai-react-v1', 'plai-drive-v1', 'plai-rally-v1', 'plai-transfer-v1',
           'plai-partners-v1', 'plai-position-v1')


def _load(path, seal):
    doc = audit._sealed(path, seal)
    if (doc.get('method') not in METHODS or doc['videoSha256'] != PINS[TEST][0]
            or doc.get('sourceIdentityVerified') is not True or doc.get('mask') != [0,0,.35,.28]
            or doc.get('wallMask') != [.65,0,.35,.15] or type(doc.get('changeEnds',True)) is not bool
            or any(doc.get(k) is not False for k in
                   ('audioUsed','complete','scoreCertified','scoreEligible','teamMappingVerified'))
            or any(p.get('manual') or p.get('side') not in ('near','far',None)
                   for p in doc['points'])):
        raise ValueError('expected private video-only 219 prediction')
    if doc['method'] in ('plai-partners-v1','plai-position-v1'):
        if (doc.get('scenarioOnly') is not True or doc.get('changeEnds') is not False or
                doc.get('cuts')!=[] or 'scorecard' not in doc):
            raise ValueError('expected experimental fixed-end scenario')
    if doc['method'] in ('plai-transfer-v1','plai-partners-v1','plai-position-v1'):
        pin = doc.get('modelSha256')
        if not isinstance(pin,str) or len(pin)!=64 or set(pin)-set('0123456789abcdef'):
            raise ValueError('invalid model digest')
    if 'scorecard' in doc:
        expected = build(doc['points'],doc['rules'],doc['cuts'],change_ends=doc.get('changeEnds',True))
        # Resolve the same conditional state space before opening any crops.
        if json.dumps(doc['scorecard'],sort_keys=True,allow_nan=False) != json.dumps(
                expected,sort_keys=True,allow_nan=False):
            raise ValueError('inconsistent conditional timeline')
    return doc


def _pair(events, times, *, offset=2, tolerance=3):
    """Monotone, one-to-one, maximize count then minimize absolute lag error."""
    shifted = [dict(t=t+offset) for t in times]
    return [(i,j) for i,j in _align(events,shifted,tolerance) if i is not None and j is not None]


def _control(events, times, duration, observed):
    if not times or not events:
        return None
    counts = []
    for k in range(1,21):
        shifted = sorted((t+duration*k/21)%duration for t in times)
        counts.append(len(_pair(events,shifted)))
    ordered = sorted(counts)
    return dict(shifts=20,shiftMedian=(ordered[9]+ordered[10])/2,
                shiftMin=ordered[0],shiftMax=ordered[-1],
                shiftsMeetingOrExceedingObserved=sum(x>=observed for x in counts))


def _coverage(events,pairs,winners):
    """Keep misses and abstentions in the denominators, with no row optimization."""
    covered = [(events[i]['team'],winners[j]) for i,j in pairs if winners[j] is not None]
    direct = sum(row==team for row,team in covered)
    return dict(predictedTeams=sum(t is not None for t in winners),
                matchedTeams=len(covered), matchedAbstentions=len(pairs)-len(covered),
                fractionOfTransitions=round(len(covered)/len(events),5) if events else None,
                team0Top=dict(agree=direct,disagree=len(covered)-direct),
                team0Bottom=dict(agree=len(covered)-direct,disagree=direct))


def _compare(doc, events, old, visual):
    points, duration = doc['points'], doc['duration']
    times = [p['t'] for p in points]
    pairs = _pair(events,times)
    result = dict(method=doc['method'],changeEnds=doc.get('changeEnds',True),predictionWindows=len(points),
                  minusOneToPlusFiveSeconds=len(pairs),unmatchedTransitions=len(events)-len(pairs),
                  unmatchedPredictions=len(points)-len(pairs),
                  withinOneSecond=len(_pair(events,times,offset=0,tolerance=1)),
                  numericControl=_control(events,times,duration,len(pairs)),
                  strictTeams=_coverage(events,pairs,[p['team'] for p in points]))
    if doc['method']=='plai-transfer-v1':
        result['modelSha256'] = doc['modelSha256']
    if not result['changeEnds']:
        # Independent of cumulative score, conditional on uninterrupted fixed ends.
        # Never turn a camera change into a fresh team assignment.
        first_cut = min(doc['cuts'],default=duration+1)
        sides = [None if p['t']>=first_cut or p['side'] is None else int(p['side']=='far')
                 for p in points]
        cov = _coverage(events,pairs,sides)
        result['fixedEnds'] = dict(verified=False,matchedSides=cov['matchedTeams'],
                                   nearTopAgree=cov['team0Top']['agree'],
                                   nearBottomAgree=cov['team0Bottom']['agree'])
    if 'scorecard' in doc:
        timeline = doc['scorecard']['timeline']
        winners = [r['winnerTeam'] for r in timeline]+[None]*(len(points)-len(timeline))
        result['conditionalTeams'] = _coverage(events,pairs,winners)
    for name,reference in (('legacyNumeric',old), ('visualTimingOnly',visual)):
        observed = len(_pair(reference,times))
        result[name] = dict(minusOneToPlusFiveSeconds=observed,
                            control=_control(reference,times,duration,observed))
    return result


def review(video, forecasts, *, include_dim=False):
    """Ordered (path, SHA-256) pairs. Never expose private events, names or times."""
    pairs = list(forecasts)
    if not pairs or not video.is_file() or video.suffix.lower() not in ('.mp4','.mov'):
        raise ValueError('a recording and at least one sealed forecast are required')
    docs = [_load(path, seal) for path,seal in pairs]
    duration = docs[0]['duration']
    if any(doc['duration']!=duration for doc in docs) or audit.sha(video)!=PINS[TEST][0]:
        raise ValueError('wrong source or clock')
    frames = audit.crops(video.resolve(),duration)
    events,stats = point_audit.decode(frames,duration)
    old,visual,legacy = audit.review(frames,duration)
    reports = [_compare(doc, events, old, visual) for doc in docs]
    extra = {}
    if include_dim:
        from . import coverage, journal
        expanded,metrics = coverage.decode(frames,duration)
        extra['journal'] = journal.summary(frames,duration,docs)
        extra['expanded'] = dict(ocr=metrics,reports=[_compare(d,expanded,old,visual) for d in docs])
    if audit.sha(video)!=PINS[TEST][0] or any(audit.sha(path)!=seal for path,seal in pairs):
        raise ValueError('inputs changed during audit')
    return dict(schema='plai-postseal-review-v1',ocr=stats,legacy=legacy,reports=reports,
                sameVideoDigest=True,teamMappingVerified=False,referenceVerified=False,
                complete=False,scoreEligible=False,scoreCertified=False,**extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('--prediction',type=Path,action='append',required=True)
    parser.add_argument('--sha256',action='append',required=True)
    args = parser.parse_args()
    if len(args.prediction)!=len(args.sha256):
        parser.error('one SHA-256 required per forecast')
    try:
        result = review(args.video,zip(args.prediction,args.sha256,strict=True))
        text = json.dumps(result,separators=(',',':'),allow_nan=False)
    except (KeyError,TypeError,ValueError,OSError,OverflowError,IndexError):
        parser.exit(2,'Cannot validate sealed forecasts, video or private review. No result.\n')
    print(text)


if __name__=='__main__':
    main()
