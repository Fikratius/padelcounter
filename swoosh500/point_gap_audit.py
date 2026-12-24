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
    return dict(predictedPoints=count,decodedReferenceEvents=len(events),countDifference=count-len(events),unmatchedReferenceCandidates=events if count==0 else [],referenceReview=ref.get('review',[]),referenceVerified=ref.get('referenceVerified') is True,referenceComplete=ref.get('complete') is True,scoreCertified=False,diagnostics=pred.get('diagnostics',{}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('prediction',type=Path);p.add_argument('reference',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.write_text(json.dumps(audit(json.loads(a.prediction.read_text()),json.loads(a.reference.read_text())),indent=2))
