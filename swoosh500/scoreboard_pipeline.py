"""Independent OCR-to-review ledger. Never supplies input to the referee."""
import argparse, hashlib, json
from pathlib import Path
from .scoreboard_fields import decode, FIELDS
from .scoreboard_ledger import build

def run(observations, layout, out, *, golden=False, tiebreak_target=7):
    raw=observations.read_bytes(); config=layout.read_bytes()
    data=json.loads(raw); cal=json.loads(config)
    if data.get('schema')!='scoreboard-ocr-observations-v1' or data.get('independentOfReferee') is not True: raise ValueError('independent OCR required')
    if cal.get('roi')!=data['roi'] or cal.get('scale')!=3: raise ValueError('layout coordinate system mismatch')
    fields=cal['fields']
    if set(fields)!=set(FIELDS) or any(len(r)!=4 or min(r[:2])<0 or min(r[2:])<=0 for r in fields.values()): raise ValueError('invalid field layout')
    rows=decode(data['observations'],fields)
    ledger=build(rows,golden=golden,tiebreak_target=tiebreak_target)
    ledger.update(schema='scoreboard-review-ledger-v1',observations_sha256=hashlib.sha256(raw).hexdigest(),layout_sha256=hashlib.sha256(config).hexdigest(),samples=len(rows),decoded=sum(r['state'] is not None for r in rows),independentOfReferee=True)
    out.write_text(json.dumps(ledger,indent=2));return ledger

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('observations','layout','out'):p.add_argument(name,type=Path)
    p.add_argument('--golden',action='store_true');p.add_argument('--tiebreak-target',type=int,default=7)
    a=p.parse_args();run(a.observations,a.layout,a.out,golden=a.golden,tiebreak_target=a.tiebreak_target)
if __name__=='__main__':main()
