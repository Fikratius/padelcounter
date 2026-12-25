"""Detect format ambiguity without inferring missing points."""
import json,argparse
from pathlib import Path

def audit(rows):
    out=[]
    for r in rows:
        c=r['cells'];p=[c.get(k+'_points','') for k in ('top','bottom')];g=[c.get(k+'_games','') for k in ('top','bottom')]
        if any(not v for v in p+g): reason='incomplete'
        elif all(v in ('0','15','30','40','AD') for v in p):reason='ordinary_compatible'
        elif all(v.isdigit() and int(v)<=14 for v in p):reason='numeric_points_format_review'
        else:reason='invalid_or_unknown'
        out.append(dict(frame=r['frame'],games=g,points=p,status=reason))
    return dict(rows=out,formatVerified=False,referenceEligible=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args();a.output.write_text(json.dumps(audit(json.loads(a.input.read_text())),indent=2))
