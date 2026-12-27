"""Use ball flight to propose boundaries. Never impute a team after a missed decision."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmark.plai_blind.replay import WEIGHTS, probe, project, save, sha
from benchmark.plai_blind.verify import score_progress
from benchmark.plai_input.intake import private_path
from benchmark.wpt_rallies.motion_features import contextual, vote
from swoosh500.plai_silent import PINS, TEST


def classify(windows, hz, mini, cuts, model):
    """Map a ball window to observed context. Never cross a cut for the background."""
    result = []
    background = None
    last_scene = None
    for start, last, scene in windows:
        if scene != last_scene:
            end = next((c for c in cuts if c>scene), None)
            a = int(np.ceil(scene*6/hz))
            b = int(np.ceil(end*6/hz)) if end is not None else len(mini)
            # The existing WPT forest uses a sparse full-scene median.
            pool = mini[a:b:90]
            background = np.median(pool, axis=0).astype(np.int16) if len(pool)>=3 else None
            last_scene = scene
        first = int(np.ceil(start*6/hz))
        stop = int(np.floor(last*6/hz))+1
        clip = mini[max(first,stop-35):stop]
        reason = value = side = None
        if background is None or len(clip)<6:
            reason = 'insufficient_context'
        elif last-start>90*hz:
            reason = 'prolonged_activity'
        else:
            value = vote(contextual(clip,background),model)
            if abs(value-.5)<.08:
                reason = 'weak_vote'
            else:
                side = 'near' if value>=.5 else 'far'
        result.append(dict(start=round(float(start/hz),4),t=round(float(last/hz),4),
                           side=side,reason=reason,nearVote=value))
    return result


def replay(path, rules, *, joint=False):
    from . import pixels, tracks
    path = private_path(path)
    digest = sha(path)
    if digest != PINS[TEST][0]:
        raise ValueError('expected pinned 219')
    duration, packets = probe(path)
    score_progress([],rules)
    weights = WEIGHTS.with_name('detector.json')
    model = json.loads(WEIGHTS.read_bytes())
    if model['schema']!='wpt-player-motion-v1' or model['trainingVideo']==digest:
        raise ValueError('wrong model or training source')
    scores, mini, cuts, hz = pixels.extract(path, duration, packets)
    if (len(scores)!=packets or abs(len(mini)-duration*6)>2
            or not np.isfinite(scores).all() or sha(path)!=digest):
        raise ValueError('incomplete or changed recording')
    if joint:
        from . import joint as fusion
        windows, stats, values = fusion.segment(scores,mini,cuts,hz)
    else:
        windows, stats = tracks.segment(scores,cuts,hz)
    votes = classify(windows,hz,mini,cuts,model)
    if joint:
        stats.update(fusion.combine(votes,windows,scores,values,hz))
    times = [round(float(i/hz),4) for i in cuts]
    points = project(votes,rules,times)
    progress = score_progress(points,rules)
    return dict(schema='plai-blind-prediction-v1', method='plai-joint-v1' if joint else 'plai-ball-flight-v1',
                videoSha256=digest, duration=duration, videoPackets=packets, rules=rules,
                samples=len(scores), points=points, projectedFromZero=progress, cuts=times,
                modelSha256=sha(WEIGHTS), detectorSha256=sha(weights), flight=stats,
                mask=[0,0,.35,.28], overlayMasked=True, audioUsed=False, referenceProvided=False,
                manual=False, realVideo=None, synthetic=None, heldOut=False, teamMappingVerified=False,
                sourceIdentityVerified=True, complete=False, zeroStart=False,
                continuous=not times, estimated=True, scoreEligible=False, scoreCertified=False,
                blockedBy=progress['blockedBy'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--format',choices=('golden','advantage'),required=True)
    p.add_argument('--sets-to-win',type=int,choices=(1,2,3),required=True)
    p.add_argument('--joint', action='store_true', help='use joint ball and player motion')
    args = p.parse_args()
    out = private_path(args.out)
    if out.exists():
        p.error('new private output required')
    doc = replay(args.video,dict(format=args.format,setsToWin=args.sets_to_win),joint=args.joint)
    seal = save(doc,out)
    print(json.dumps(dict(predictionSha256=seal,samples=doc['samples'],windows=len(doc['points']),
                          sideVotes=sum(p['side'] is not None for p in doc['points']),
                          cuts=len(doc['cuts']),flight=doc['flight'],audioUsed=False,scoreCertified=False,
                          projectedPointPrefix=doc['projectedFromZero']['pointCount'])))


if __name__=='__main__':
    main()
