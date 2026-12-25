"""Read-only audit of the partial WPT men's broadcast reference, after inference."""
from pathlib import Path
import hashlib
import json

D = Path(__file__).parent
SHA = '1ec35c94ce13ad7f1a53fb75e303973500bb86a3c515b35c31d142590f096caa'
VALUES = (0,15,30,40)


def decode(text):
    fields = [list(map(int, token.split(':'))) for token in text.split()]
    if len(fields) not in (2,3) or any(len(f)!=2 for f in fields):
        raise ValueError('score format')
    return fields[:-2],fields[-2],[VALUES.index(t) for t in fields[-1]]


def step(score, team):
    # No tie-break occurs in the observed section. At 40–40 the next point wins.
    sets,g,p = decode(score)
    p[team] += 1
    if p[team]==4:
        g[team] += 1
        p = [0,0]
        if g[team] >= 6 and g[team]-g[1-team]>=2:
            sets.append(g)
            g = [0,0]
    return ' '.join(f'{a}:{b}' for a,b in [*sets,g,[VALUES[i] for i in p]])


def derive(rows,orientations):
    points,gaps = [],[]
    block = 1
    side = {game:near for game,witness,near in orientations}
    for _,first,score in rows:
        sets,g,p = decode(score)
        game = score.rsplit(' ',1)[0]
        total = sum(g)+sum(map(sum,sets))
        if side.get(game) != ((total+1)//2)%2:
            raise ValueError('side disagrees with end changes')
    for (a,b,prev),(c,d,cur) in zip(rows,rows[1:]):
        if not (0<=a<b<c<d<53953 and all(t%15==0 for t in (a,b,c,d))):
            raise ValueError('sample order')
        obs = dict(from_s=b/30,to_s=c/30,before=prev,after=cur)
        match = [i for i in range(2) if step(prev,i)==cur]
        if len(match)!=1:
            gaps.append(dict(**obs,reason='not_one_point'))
            block += 1
            continue
        sets,g,p = decode(prev)
        box = None if p==[3,3] else ('right','left')[sum(p)%2]
        points.append(dict(t=c/30,frame=c,team=match[0],nearTeam=side[prev.rsplit(' ',1)[0]],
                           serveBox=box,block=block,**obs))
    return points,gaps


def verify(video=None):
    doc = json.loads((D/'FinalM.json').read_text(encoding='utf8'))
    if video:
        with open(video,'rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:
                raise ValueError('different source')
    if doc['complete'] is not False or doc['videoSha256']!=SHA or doc['fps']!=30:
        raise ValueError('invalid provenance')
    points,gaps = derive(doc['states'],doc['orientations'])
    if doc['points'] != points or doc['gaps'] != gaps:
        raise ValueError('inconsistent reference')
    for game,frame,near in doc['orientations']:
        if not any(a<=frame<=b and score.rsplit(' ',1)[0]==game for a,b,score in doc['states']):
            raise ValueError('orientation outside game')
    return dict(states=len(doc['states']),points=len(points),gaps=len(gaps),complete=False)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',type=Path)
    print(json.dumps(verify(parser.parse_args().video)))
