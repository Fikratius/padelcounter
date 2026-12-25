"""Diagnostic counts, not a certified scoring funnel."""
import argparse,json
from pathlib import Path

def audit(p):
    d=p['diagnostics']; depth=d.get('depthAudit',{}); serve=d.get('serveDiagnostics',{}); observed=d.get('observed'); valid=depth.get('validDepth'); windows=d.get('serveWindows'); rallies=len(p['rallies']); points=p['estimatedScore']['pointCount']
    return dict(observed=observed,validDepth=valid,depthCoverage=valid/observed if observed and valid is not None else None,serveWindows=windows,rallies=rallies,points=points,serveRejections=serve,firstEmptyStage=next((k for k,v in [('observations',observed),('measuredDepth',valid),('serveWindows',windows),('rallies',rallies),('points',points)] if v==0),None),scoreCertified=False,countsAreNotUniqueEvents=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('prediction',type=Path);a.add_argument('output',type=Path);p=a.parse_args();p.output.write_text(json.dumps(audit(json.loads(p.prediction.read_text())),indent=2))
