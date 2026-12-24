"""Join independent OCR observations before decoding transitions."""
import argparse,json,hashlib
from pathlib import Path
from .scoreboard_cell_review import run

def join(chunks):
    if not chunks: raise ValueError('no chunks')
    layout=chunks[0]['layout']; rows={}
    for c in chunks:
        if c.get('independentOfReferee') is not True or c['layout']!=layout: raise ValueError('incompatible independent chunks')
        for r in c['rows']:
            t=float(r['t'])
            if t in rows and rows[t]!=r: raise ValueError('conflicting overlap')
            rows[t]=r
    times=sorted(rows)
    gaps=[dict(start=a,end=b) for a,b in zip(times,times[1:]) if b-a>.251]
    result=run(dict(independentOfReferee=True,rows=[rows[t] for t in times]),max_gap=.251)
    result.update(chunkCount=len(chunks),samplingGaps=gaps,referenceVerified=False,complete=False,sourceIdentityVerified=False)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('chunks',nargs='+',type=Path);a=p.parse_args();raw=[x.read_bytes() for x in a.chunks];result=join([json.loads(x) for x in raw]);result['chunkHashes']=[hashlib.sha256(x).hexdigest() for x in raw];a.out.write_text(json.dumps(result,indent=2))
