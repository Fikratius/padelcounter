"""Post-hoc count audit. Unverified OCR is never a certified reference."""
import argparse,json
from pathlib import Path

def audit(pred,ref):
    if ref.get('independentOfReferee') is not True: raise ValueError('independent reference required')
    start,end=pred['start'],pred['end']
    if start!=0: raise ValueError('explicit source alignment required')
    events=[e for e in ref['events'] if start<=e['t']<=end]
    count=pred['estimatedScore']['pointCount']
    if not isinstance(count,int) or count<0: raise ValueError('invalid predicted count')
    awards=pred['estimatedScore'].get('pointResults',[])
    if len(awards)!=count: raise ValueError('point journal count mismatch')
    # Conservative temporal matching: unique mutual candidate only, no team-based matching.
    links=[(i,j) for i,a in enumerate(awards) for j,e in enumerate(events) if -2<=e['t']-a['t']<=8]
    pairs=[(i,j) for i,j in links if sum(k==i for k,l in links)==1 and sum(l==j for k,l in links)==1]
    matched=[dict(prediction=awards[i],reference=events[j],teamAgrees=awards[i]['team']==events[j]['winner_team']) for i,j in pairs]
    return dict(temporalMatches=matched,unmatchedPredictions=[a for i,a in enumerate(awards) if not any(k==i for k,j in pairs)],ambiguousLinks=len(links)-len(pairs),teamMappingVerified=False,predictedPoints=count,decodedReferenceEvents=len(events),countDifference=count-len(events),unmatchedReferenceCandidates=[e for j,e in enumerate(events) if not any(l==j for i,l in pairs)],referenceReview=ref.get('review',[]),referenceVerified=ref.get('referenceVerified') is True,referenceComplete=ref.get('complete') is True,scoreCertified=False,diagnostics=pred.get('diagnostics',{}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('prediction',type=Path);p.add_argument('reference',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.write_text(json.dumps(audit(json.loads(a.prediction.read_text()),json.loads(a.reference.read_text())),indent=2))
