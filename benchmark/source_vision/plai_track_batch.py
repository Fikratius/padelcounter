"""Convert cloud candidate rows to existing PARI mono hypotheses in bounded shards."""
import argparse,json,math
from pathlib import Path
from mono_tracks import generate

def run(source,out,seconds=60):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]; start=None; last=-math.inf; count=0; shards=[]
    def flush(boundary):
        nonlocal rows,count
        tracks=generate(rows)
        tracks=[t for t in tracks if t['windowStart']<boundary]
        name=f'tracks-{len(shards):05d}.json'
        for i,t in enumerate(tracks): t['id']=f'{name}:{i}'
        tmp=out/(name+'.tmp')
        tmp.write_text(json.dumps(tracks,separators=(',',':')))
        tmp.replace(out/name)
        shards.append({'file':name,'hypotheses':len(tracks)})
        count+=len(tracks)
        rows=[r for r in rows if r['t']>=boundary]
    with source.open() as f:
        for line in f:
            r=json.loads(line); t=float(r['t'])
            if not math.isfinite(t) or t<=last: raise ValueError('invalid clock')
            last=t
            if start is None: start=t
            # Existing tracker expects triples; third field unused.
            r['candidates']=[[float(x),float(y),0.] for x,y in r['candidates']]
            rows.append(r)
            if t>=start+seconds+.35:
                flush(start+seconds); start+=seconds
    if rows: flush(math.inf)
    (out/'manifest.json').write_text(json.dumps({'shards':shards,'hypotheses':count,'identityCertified':False,'scoreCertified':False},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.source,a.out)
