"""Post-hoc check. Only this step opens the men's scores and manual comparisons."""
import argparse
from collections import Counter
import json
from pathlib import Path

from ..track_recovery.train import dump,sha
from ..wpt_reference.verify import verify
from .rallies import HERE,align

REFERENCE=HERE.parent/'wpt_reference/FinalM.json'
FILES=('predictions','recheck','motion','sequence')


def compare(doc,ref):
    if (doc['videoSha256']!=ref['videoSha256'] or doc['fps']!=ref['fps'] or
            not doc['estimated'] or doc['scoreEligible'] is not False or doc['productionEligible'] is not False):
        raise ValueError('unverified inputs')
    clips=doc['clips']
    points=ref['points']
    active=[i for i,c in enumerate(clips) if not c.get('skip')]
    pairs={active[i]:j for i,j in align([clips[i] for i in active],points)}
    rest=[i for i in active if i not in pairs]
    gaps={rest[i]:j for i,j in align([clips[i] for i in rest],ref['gaps'])}
    rows=[]
    for i,row in enumerate(clips):
        who=row['winner']
        detail=None
        k='skip' if row.get('skip') else 'unmatched'
        if i in pairs:
            detail=points[pairs[i]]
            k='unknown' if who is None else 'correct' if who==detail['team'] else 'wrong'
        if i in gaps:
            detail=ref['gaps'][gaps[i]]
            k='gap'
        detail=detail or {}
        rows.append(dict(**row,kind=k,index=i,reference=detail.get('team'),before=detail.get('before'),
                         after=detail.get('after'),block=detail.get('block')))
    for j,p in enumerate(points):
        if j not in pairs.values():
            rows.append(dict(start=round(p['from_s']*30),end=p['frame'],nearTeam=None,winner=None,
                             reference=p['team'],before=p['before'],after=p['after'],kind='missing',
                             observed=None,block=p['block']))
    rows.sort(key=lambda row:row['end'])
    counts=Counter(r['kind'] for r in rows)
    agreed=[r for r in rows if r.get('agreement') and r['reference'] is not None]
    stats=dict(counts=counts,refPoints=len(points),matched=len(pairs),
               correctTeamBinding=sum(clips[i]['nearTeam']==points[j]['nearTeam'] for i,j in pairs.items()),
               proposalsWithoutPoint=sum(r['kind'] in ('gap','unmatched') and r['winner'] is not None for r in rows),
               orderedWinnersExact=bool(len(points)==len(pairs)==len(active)==counts['correct']),
               agreement=dict(total=len(agreed),correct=sum(r['kind']=='correct' for r in agreed)))
    if doc['method']=='forest':
        stats['lastPositionRuleCorrect']=sum(clips[i]['lastPositionRule']==points[j]['team'] for i,j in pairs.items())
    return rows,stats


def compare_archives():
    verify()
    ref=json.loads(REFERENCE.read_bytes())
    reports={}
    for phase in FILES:
        f=HERE/(phase+'.json')
        doc=json.loads(f.read_bytes())
        rows,stats=compare(doc,ref)
        reports[phase]=dict(**stats,fileSha256=sha(f))
    score=json.loads((HERE/'score.json').read_bytes())
    if score['scoreEligible'] or score['videoSha256']!=doc['videoSha256']:
        raise ValueError('wrong board or source')
    prefix=0
    for state,point in zip(score['states'],ref['points']):
        row=rows[state['index']]
        if row['kind']!='correct' or point['after']!=row['after'] or point['team']!=state['winner']:
            break
        view=' '.join(':'.join(map(str,s)) for s in [state['games'],state['points']])
        if view!=point['after']:
            break
        row['experimentalScore']=view
        prefix+=1
    return dict(videoSha256=ref['videoSha256'],frames=doc['frames'],fps=doc['fps'],referenceSha256=sha(REFERENCE),
                scoreEligible=False,complete=False,developmentOnly=True,alignedBy='edit time, slack 2s, no team input',
                comparisons=reports,correctScorePrefix=prefix,blockedBy=score['blockedBy'],rows=rows)


def locate(folder,labels):
    import numpy as np
    from .recheck import scan
    from .detector import read
    from ..track_recovery.train import source
    if read(folder)[-1]['sha256']!=json.loads(REFERENCE.read_bytes())['videoSha256']:
        raise ValueError('wrong evaluation video')
    truth,_=source(labels,'M')
    x=np.load(folder/'scores.npy')
    choice=x[np.arange(len(x)),x[:,:,0].argmax(1),1:]
    valid=np.isfinite(truth[:,0])
    model=json.loads((HERE/'weights/side.json').read_bytes())
    _,observed,interpolated=scan(folder,'sky-top',model)
    def metric(pos):
        e=np.linalg.norm(pos[valid]-truth[valid],axis=1)
        return dict(targets=len(e),within5=int((e<=5).sum()),within10=int((e<=10).sum()),
                    within15=int((e<=15).sum()),missing=int(np.isnan(e).sum()))
    return dict(annotatedRange=np.flatnonzero(valid)[[0,-1]].tolist(),historyFromTruth=False,
                firstProposal=metric(np.load(folder/'positions.npy')[:,0]),network=metric(choice),
                colourAndSupport=metric(observed),withInterpolation=metric(interpolated),
                scoreEligible=False,developmentOnly=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--cache',type=Path)
    a.add_argument('--labels',type=Path)
    opts=a.parse_args()
    if bool(opts.cache)!=bool(opts.labels):
        a.error('pass --cache and --labels together')
    opts.out.mkdir(exist_ok=True,parents=True)
    result=compare_archives()
    dump(opts.out/'audit.json',result)
    if opts.cache:
        dump(opts.out/'localization.json',locate(opts.cache,opts.labels))
    print(json.dumps(result['comparisons'],indent=2))
