"""Replay joint flight hypotheses with independent pre-fusion image-chain IDs.

No new video download. The chain gate is evaluated on the same hypotheses as
the first mono/stereo benchmark to isolate changes caused by identity linkage.
"""
import json,sys,math
from collections import defaultdict
from stereo import ROOT,load,dump
from mono_identity import chain
from mono_stereo import assemble
from continuous_track import surface_contacts
from contact_bridge import bridges

def run(inp,out):
    d=load(inp);result=[]
    for r in d:
        ma,mb=chain(r['monoA']),chain(r['monoB'])
        hs=[{**h,'chainPair':[ma['mapping'][h['monoA']],mb['mapping'][h['monoB']]]} for h in r['hypotheses']]
        # Independent chain membership is computed entirely from one camera,
        # before the 3D hypotheses are allowed to merge.
        for mode,gate in [('original',False),('chain_gate',True)]:
            tracks,amb=assemble(hs,require_chain=gate)
            result.append(dict(id=r['id'],split=r['split'],variant=r['variant'],mode=mode,tracks=tracks,suppressedAmbiguous=amb,contacts=surface_contacts(tracks),bridges=bridges(tracks),monoChainsA=len(ma['chains']),monoChainsB=len(mb['chains'])))
    dump(out,result)
    refs={k:load(ROOT/f'{k}/anchors.json') for k in ('real13','real15')}
    rows=[];total={}
    for s in result:
        ref=refs.get(s['split'],{}).get(str(s['id']));obs=[o for tr in s['tracks'] for o in tr['observations']]
        row={k:v for k,v in s.items() if k!='tracks'}
        row.update(published=len(obs),tracks=len(s['tracks']),longestSeconds=max((t['end']-t['start'] for t in s['tracks']),default=0),longestObservations=max((len(t['observations']) for t in s['tracks']),default=0))
        if ref:
            idx={1:defaultdict(list),2:defaultdict(list)}
            for o in obs:
                c=o['source'];idx[1][c['frame']].append(c['a']);idx[2][c['gopro_frame']].append(c['b'])
            row.update(marks=0,correct=0,wrong=0,missing=0)
            for cam,marks in ref.items():
                for fr,x,y in marks:
                    row['marks']+=1;p=idx[int(cam)][fr]
                    if any(math.dist((x,y),z)<=15 for z in p):row['correct']+=1
                    elif p:row['wrong']+=1
                    else:row['missing']+=1
            q=total.setdefault(s['variant']+'/'+s['mode'],dict(marks=0,correct=0,wrong=0,missing=0,published=0,tracks=0))
            for k in q:q[k]+=row[k]
        else:
            row['nearNetControl']=[dict(t=o['t'],xyz=o['source']['xyz'],trackId=o['trackId']) for o in obs if abs(o['t']-36.9)<=.5 and abs(o['source']['xyz'][1]-10)<1]
        rows.append(row)
    report=dict(total=total,rows=rows,limitations=['Same joint hypotheses; identity gate only affects stitching.','Per-view marks, not certified real ball identity.','No automatic confirmed contact or point.'])
    dump(str(out)+'.audit.json',report);print('MONO_CHAIN_REPLAY '+json.dumps(report),flush=True)
if __name__=='__main__':run(*sys.argv[1:3])
