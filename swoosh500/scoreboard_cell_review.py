"""Conservative independent cell OCR review; never used as referee input."""
import argparse,json,hashlib
from pathlib import Path
from .scoreboard_ledger import build
from .scoreboard_quality import assess
FIELDS=('games_top','games_bottom','points_top','points_bottom')
def run(data, min_confidence=65, max_gap=2.5):
    if data.get('independentOfReferee') is not True: raise ValueError('independent source required')
    rows=[]; partial=[]
    for row in data['rows']:
        fields={}; confidence=[]
        for field in FIELDS:
            allowed=set('01234567') if field.startswith('games') else {'0','15','30','40','AD'}
            hits=[(str(x['text']).strip().upper(),float(x['confidence'])) for x in row['fields'].get(field,[]) if float(x['confidence'])>=min_confidence]
            values={v for v,c in hits}
            fields[field]=next(iter(values)) if len(values)==1 and values<=allowed else None
            if fields[field] is not None: confidence.append(min(c for v,c in hits))
        state=None
        if all(v is not None for v in fields.values()):
            state=((int(fields['games_top']),int(fields['games_bottom'])),(fields['points_top'],fields['points_bottom']))
        rows.append(dict(t=row['t'],state=state,confidence=min(confidence) if state else 0))
        partial.append(dict(t=row['t'],fields=fields))
    ledger=build(rows,min_confidence=min_confidence,max_gap=max_gap)
    ledger.update(independentOfReferee=True,samples=len(rows),decoded=sum(r['state'] is not None for r in rows),coverage={f:sum(r['fields'][f] is not None for r in partial) for f in FIELDS},partial=partial)
    ledger["referenceAdmission"]=assess(ledger)
    return ledger
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args();raw=a.source.read_bytes();result=run(json.loads(raw));result['sourceSha256']=hashlib.sha256(raw).hexdigest();a.out.write_text(json.dumps(result,indent=2))
