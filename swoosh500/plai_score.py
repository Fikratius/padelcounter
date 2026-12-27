"""Run SWOOSH on one authorized fixed-camera PLAI match, privately and silently."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np

from benchmark.plai_ball import drive, ends, joint, outcome, pixels, rally, scorecard, tempo, view
from benchmark.plai_ball.__main__ import classify
from benchmark.plai_blind.replay import WEIGHTS, probe, project, save, sha
from benchmark.plai_blind.verify import score_progress
from benchmark.plai_input.intake import private_path
from benchmark.source_vision.plai_visual import MASK, WALL
from swoosh500.plai_silent import PINS

DEFAULT = ('rally',)
COMPARISON = ('rally', 'joint', 'tempo', 'react', 'drive')


def _forecast(method, stream, rules, data, appearance, change):
    scores, mini, cuts, hz = stream
    model = json.loads(WEIGHTS.read_bytes())
    if model.get('schema')!='wpt-player-motion-v1' or model['trainingVideo']==data['videoSha256']:
        raise ValueError('wrong model or training source')
    if method in ('drive','rally'):
        segmenter = rally if method=='rally' else drive
        windows,stats,power,selected = segmenter.segment(scores,mini,cuts,hz)
    else:
        segmenter = joint if method=='joint' else tempo
        windows,stats,power = segmenter.segment(scores,mini,cuts,hz)
        selected = scores
    votes = classify(windows,hz,mini,cuts,model)
    stats.update(joint.combine(votes,windows,selected,power,hz))
    if method in ('drive','rally'):
        votes = drive.classify(votes,windows,selected,hz)
    elif method=='react':
        votes = outcome.decide(windows,votes,scores,mini,cuts,hz)

    times = [round(float(c/hz),4) for c in cuts]
    card = scorecard.build(votes,rules,times,change_ends=change)
    # Preserve strict prefix semantics for old consumers, including when
    # conditional winners can be recovered on later, unambiguous sides.
    points = project(votes,rules,times,change_ends=change)
    progress = score_progress(points,rules)
    return dict(**data,schema='plai-blind-prediction-v1',method='plai-'+method+'-v1',
                points=points,rules=rules,scorecard=card,projectedFromZero=progress,
                blockedBy=progress['blockedBy'],flight=stats,cuts=times,changeEnds=change,
                appearance=appearance,continuous=not times,samples=len(scores),
                mask=list(MASK),wallMask=list(WALL),overlayMasked=True,
                audioUsed=False,referenceProvided=False,manual=False,estimated=True,
                complete=False,zeroStart=False,heldOut=False,sourceIdentityVerified=True,
                realVideo=None,synthetic=None,teamMappingVerified=False,scoreEligible=False,
                scoreCertified=False,modelSha256=sha(WEIGHTS),detectorSha256=sha(pixels.DETECTOR))


def _summary(doc,seal):
    card = doc['scorecard']
    end = card['end']
    sides = Counter(p['side'] for p in doc['points'])
    votes = sides['near']+sides['far']
    return dict(predictionSha256=seal,windows=len(doc['points']),near=sides['near'],far=sides['far'],
                abstentions=sides[None],singleSideOnly=votes>0 and min(sides['near'],sides['far'])==0,
                strictPrefix=doc['projectedFromZero']['pointCount'],
                agreedTeams=sum(r['winnerTeam'] is not None for r in card['timeline']),
                processedWindows=len(card['timeline']),uniquePrefix=card['uniquePrefix'],
                distinctEndScores=end['distinctScores'] if end else None,
                finishedStates=end['finishedStates'] if end else None,
                blocked=card['blockedBy']['reason'] if card['blockedBy'] else None,
                openTail=doc['flight']['openTail'],scoreCertified=False)


def _write(folder,stream,rules,digest,duration,methods,mode,*,transfer=False):
    scores,mini,cuts,hz = stream
    if (hz!=30 or abs(len(scores)-duration*hz)>1.5 or abs(len(mini)-duration*6)>2
            or not np.isfinite(scores).all() or digest not in {row[0] for row in PINS.values()}):
        raise ValueError('unapproved, incomplete, or non-30 Hz video')
    if (not methods or len(set(methods))!=len(methods) or set(methods)-set(COMPARISON)
            or mode not in ('auto','fixed','standard')):
        raise ValueError('unknown mode or methods')
    appearance = ends.analyse(mini,cuts,hz)
    change = not appearance['fixedEndsLikely'] if mode=='auto' else mode=='standard'
    data = dict(videoSha256=digest,duration=duration,videoPackets=len(scores))
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    manifest = dict(**data,schema='swoosh-plai-score-v1',forecasts={},endPolicy=mode,
                    changeEnds=change,appearance=appearance,scoreCertified=False,
                    audioUsed=False,overlayMasked=True,wallMask=list(WALL))

    def store(name,doc,viewer=None,comparisons=()):
        seal = save(doc,folder/(name+'.json'))
        manifest['forecasts'][name] = _summary(doc,seal)
        if doc.get('scenarioOnly'):
            manifest['forecasts'][name].update(scenarioOnly=True, weakDecisions=doc['weakDecisions'],
                excludedForVisibility=doc.get('excludedForVisibility',0))
        if viewer:
            html = view.render(doc, comparisons=comparisons)
            path = folder/(name+'.html')
            fd = os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            with os.fdopen(fd,'w',encoding='utf-8') as f:
                f.write(html)
            manifest[viewer] = sha(path)

    for method in methods:
        doc = _forecast(method,stream,rules,data,appearance,change)
        store(method,doc,'viewerSha256' if method=='rally' else None)
    if transfer:
        from . import plai_transfer as trained
        if (digest!=PINS[trained.TEST][0] or rules!=dict(format='golden',setsToWin=2)
                or mode!='auto'):
            raise ValueError('transfer expects pinned 219 and provisional rules')
        for name,weights,pin in [('transfer',trained.FROZEN,trained.FROZEN_SHA),
                                 ('extended',trained.LONG_FROZEN,trained.LONG_SHA)]:
            if sha(weights)!=pin:
                raise ValueError('changed transfer model')
            doc = trained.predict(stream,duration,json.loads(weights.read_bytes()),pin)
            store(name,doc,name+'ViewerSha256')
            if name=='extended' and not doc['changeEnds'] and len(mini)>=90:
                from benchmark.plai_ball import partners
                scenario=partners.forecast(mini,doc)
                store('partners',scenario,'partnersViewerSha256')
                store('position',partners.position(scenario),'positionViewerSha256',(scenario,doc))
    save(manifest,folder/'manifest.json')
    return manifest


def process(video, out, rules, *, compare=False, mode='auto', transfer=False):
    """No references, OCR or audio. Only the approved, SHA-pinned PLAI cohort."""
    path,folder = private_path(video),private_path(out)
    if folder.exists():
        raise FileExistsError('use a new private output directory')
    score_progress([],rules)
    digest = sha(path)
    if digest not in {row[0] for row in PINS.values()}:
        raise ValueError('outside the approved PLAI cohort')
    duration,packets = probe(path)
    if pixels._clock(duration,packets)[0]!=30:
        raise ValueError('expected 30 Hz camera')
    stream = pixels.extract(path,duration,packets)
    if len(stream[0])!=packets or sha(path)!=digest:
        raise ValueError('incomplete or changed recording')
    return _write(folder,stream,rules,digest,duration,COMPARISON if compare else DEFAULT,mode,transfer=transfer)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--format',choices=('golden','advantage'),required=True)
    p.add_argument('--sets-to-win',type=int,choices=(1,2,3),required=True)
    p.add_argument('--ends',choices=('auto','fixed','standard'),default='auto')
    p.add_argument('--transfer',action='store_true',help='also run the 152 timing model on 219')
    p.add_argument('--compare',action='store_true')
    args = p.parse_args()
    rules = dict(format=args.format,setsToWin=args.sets_to_win)
    report = process(args.video,args.out,rules,compare=args.compare,mode=args.ends,transfer=args.transfer)
    print(json.dumps(report,allow_nan=False))


if __name__=='__main__':
    main()
