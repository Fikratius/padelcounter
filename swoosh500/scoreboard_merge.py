"""Conservative fusion of two OCR passes; never infer missing score values."""
import argparse,json,hashlib
from pathlib import Path
from .scoreboard_partial import FIELDS

def merge(partial,cells):
    out=[];cr=cells['rows'];index=0
    for row in partial['rows']:
        t=row['t'];fields={};status={}
        while index+1<len(cr) and abs(cr[index+1]['t']-t)<abs(cr[index]['t']-t):index+=1
        nearby=cr[index]['fields'] if cr and abs(cr[index]['t']-t)<=.1 else {}
        for k in FIELDS:
            allowed=set('01234567') if k.startswith('games') else {'0','15','30','40','AD'}
            a=row['fields'][k];b={x['text'] for x in nearby.get(k,[]) if x['confidence']>=65 and x['text'] in allowed}
            if a in allowed:b.add(a)
            fields[k]=next(iter(b)) if len(b)==1 else None
            status[k]='observed' if len(b)==1 else 'conflict' if b else 'unknown'
        out.append({'t':t,'fields':fields,'status':status})
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('partial',type=Path);p.add_argument('cells',type=Path);p.add_argument('out',type=Path);a=p.parse_args();raw=[x.read_bytes() for x in (a.partial,a.cells)];d,c=map(json.loads,raw);assert c['schema']=='plai-cell-ocr-v1' and c['independentOfReferee'];rows=merge(d,c);a.out.write_text(json.dumps({'rows':rows,'inputSha256':[hashlib.sha256(x).hexdigest() for x in raw],'referenceVerified':False,'complete':False,'sourceIdentityVerified':False}));print('complete',sum(all(v is not None for v in r['fields'].values()) for r in rows),'conflicts',sum(v=='conflict' for r in rows for v in r['status'].values()))
