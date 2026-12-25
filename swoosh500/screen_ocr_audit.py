"""Rank regions for manual scoreboard calibration, never certify scores."""
import argparse,json,re
from collections import defaultdict
from pathlib import Path

def audit(rows):
    groups=defaultdict(list)
    for row in rows:
        for region,txt in row['texts'].items():
            groups[row['video'],region].append(tuple(re.findall(r'(?<!\d)(?:15|30|40|[0-7])(?!\d)',txt)))
    return [dict(video=v,region=r,samples=len(a),numericSamples=sum(bool(x) for x in a),distinctNumericPatterns=len(set(x for x in a if x)),referenceVerified=False) for (v,r),a in sorted(groups.items())]

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args();a.output.write_text(json.dumps(audit(json.loads(a.input.read_text())),indent=2))
