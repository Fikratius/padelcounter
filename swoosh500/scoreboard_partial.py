"""Independent per-field OCR consensus; missing fields remain unknown."""
from collections import Counter
import argparse,json,hashlib
from pathlib import Path
FIELDS={'games_top':(1200,192),'games_bottom':(1200,312),'points_top':(1368,192),'points_bottom':(1368,312)}
def decode(observations, radius=4, confidence=65):
    samples=[]
    for o in observations:
        row={}
        for field,(x,y) in FIELDS.items():
            allowed=set('01234567') if field.startswith('games') else {'0','15','30','40','AD'}
            matches=[t['text'] for t in o['tokens'] if t['text'] in allowed and t['confidence']>=confidence and abs(t['box'][0]+t['box'][2]/2-x)<65 and abs(t['box'][1]+t['box'][3]/2-y)<25]
            row[field]=matches[0] if len(matches)==1 else None
        samples.append(row)
    out=[]
    for i,o in enumerate(observations):
        window=[samples[j] for j in range(max(0,i-radius),min(len(samples),i+radius+1)) if abs(observations[j]['t']-o['t'])<=radius+.1]
        state={}
        for field in FIELDS:
            counts=Counter(r[field] for r in window if r[field] is not None)
            ranked=counts.most_common()
            state[field]=ranked[0][0] if ranked and ranked[0][1]>=3 and len(ranked)==1 else None
        out.append({'t':o['t'],'fields':state})
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args();raw=a.source.read_bytes();d=json.loads(raw)
    if d['schema']!='scoreboard-ocr-observations-v1' or d['roi']!=[0,0,.301,.235] or not d['independentOfReferee']:raise ValueError('incompatible observations')
    rows=decode(d['observations']);a.out.write_text(json.dumps({'sourceSha256':hashlib.sha256(raw).hexdigest(),'referenceVerified':False,'complete':False,'rows':rows}));print('complete observations',sum(all(v is not None for v in r['fields'].values()) for r in rows),'of',len(rows))
