"""Full-match acceptance report, independent of inference. Never certifies
anything on the basis of counts, historical winners, or simulated rays."""
import argparse,json
from pathlib import Path
from collections import Counter
import gzip

def audit(report,ref,players=None):
    if report['frames']!=report['matchHistory']['frames']:
        raise ValueError('incomplete frame journal')
    referee=report.get('referee',{})
    hist=report.get('matchHistory',{})
    identity=report.get('playerIdentity',{})
    physical=report.get('physicalAudit',{})
    seg=report.get('rallySegmentation',{})
    checks={
        '07_independent_reference':dict(passed=ref.get('referenceComplete') is True and ref.get('teamIdentityCertified') is True,authorIntervals=len(ref['rows']),historicalWinnerSides=sum(bool(q.get('outcome')) for q in ref['rows'])),
        '06_verified_game_events':dict(passed=report.get('timeline',{}).get('verifiedInputs',0)>0 and referee.get('complete') is True,verifiedEvents=report.get('timeline',{}).get('verifiedInputs',0),verifiedInputPoints=referee.get('verifiedInputPoints',0),reason=referee.get('reason')),
        '05_roster':dict(passed=identity.get('identityCertified') is True,rosterInitialized=identity.get('rosterInitialized'),conditionalAssociations=identity.get('counts',{}).get('conditional',0),counts=identity.get('counts',{})),
        '05_serve_and_rally':dict(passed=seg.get('scoreEligible') is True and seg.get('attempts',0)>0,attempts=seg.get('attempts',0),counts=seg.get('counts',{})),
        '04_physical_events':dict(passed=physical.get('verifiedContacts',0)>0 and physical.get('coverageComplete') is True,verifiedContacts=physical.get('verifiedContacts',0),racketCandidates=physical.get('racketCandidates',0)),
        '03_ball_coverage':dict(passed=hist.get('ballCoverageComplete') is True,frames=report['frames'],virtualRays=report.get('rayFrames',0),stereo=report.get('stereo',0),selected=report.get('selected',0),mono=hist.get('mono',0)),
    }
    if players:
        gaps=Counter();prev=None;complete=0;total=0
        with gzip.open(players,'rt') as f:
            for r in map(json.loads,f):
                t=r['t']
                if prev is not None:
                    dt=t-prev
                    if dt<=0:raise ValueError('player clock')
                    gaps['atMost350ms' if dt<=.35+1e-8 else 'above350ms']+=1
                prev=t;total+=1;complete+=len(r['players'])==4 and sum(p['side']==-1 for p in r['players'])==2
        checks['05_player_sampling']=dict(passed=False,playerSamples=total,completeFormationSamples=complete,gaps=dict(gaps),reason='sampling diagnostic; no certified identity or motion coverage')
    return dict(checks=checks,officialScore=report.get('score'),confirmedPoints=report.get('confirmedPoints',0),accepted=False,limitations=['Readiness diagnostics do not replace independent pointwise validation.','A score cannot be accepted from this simulated archive; verified events and reference are missing.'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('report','reference','output'):p.add_argument(k,type=Path)
    p.add_argument('--players',type=Path);a=p.parse_args()
    q=audit(json.loads(a.report.read_text()),json.loads(a.reference.read_text()),a.players)
    a.output.write_text(json.dumps(q,indent=2));print(json.dumps(q,indent=2))
