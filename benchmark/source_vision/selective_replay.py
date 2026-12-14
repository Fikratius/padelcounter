"""Choose a complete independent stereo hypothesis set, never splice tracks.

This offline segment-level fallback is deliberately conservative. It is not
a live switch and cannot recover observations that were never measured.
"""
import json,sys,math
from collections import defaultdict
from stereo import ROOT,load,dump

def choose(primary,reserve):
    rr={(r['id'],r['variant']):r for r in reserve}
    if len(rr)!=len(reserve) or len(primary)!=len(reserve):raise ValueError('incompatible windows')
    result=[]
    for p in primary:
        r=rr.pop((p['id'],p['variant']))
        if p['split']!=r['split'] or p['offset']!=r['offset']:raise ValueError('incompatible clock')
        # No labels or expected event are consulted. Preserve each track set
        # and its provenance in its entirety; no cross-branch identity claim.
        mode='selected' if p['tracks'] else 'reserve'
        src=p if mode=='selected' else r
        result.append({**src,'selectedMode':mode,'fallbackReason':None if mode=='selected' else 'no_selected_stereo_track'})
    if rr:raise ValueError('unexpected reserve windows')
    return result

def run(primary,reserve,out):
    d=choose(load(primary),load(reserve));dump(out,d)
    refs={**load(ROOT/'real13/anchors.json'),**load(ROOT/'real15/anchors.json')}
    rows=[];total={}
    for s in d:
        obs=[o for tr in s['tracks'] for o in tr['observations']]
        q=dict(id=s['id'],variant=s['variant'],mode=s['selectedMode'],tracks=len(s['tracks']),published=len(obs),contacts=len(s['contacts']),confirmedContacts=0)
        gt=refs.get(str(s['id']))
        if gt:
            idx={1:defaultdict(list),2:defaultdict(list)}
            for o in obs:
                c=o['source'];idx[1][c['frame']].append(c['a']);idx[2][c['gopro_frame']].append(c['b'])
            q.update(marks=0,correct=0,wrong=0,missing=0)
            for cam,marks in gt.items():
                for fr,x,y in marks:
                    q['marks']+=1;p=idx[int(cam)][fr]
                    if any(math.dist((x,y),z)<=15 for z in p):q['correct']+=1
                    elif p:q['wrong']+=1
                    else:q['missing']+=1
            g=total.setdefault(s['variant'],dict(marks=0,correct=0,wrong=0,missing=0))
            for k in g:g[k]+=q[k]
        rows.append(q)
    report=dict(total=total,rows=rows,limitations=['Offline whole-window fallback, not causal production switching.','No mixed tracks, no certified ball identity or contacts.','Fallback rule chosen after reviewing these development controls; requires independent test.'])
    dump(str(out)+'.audit.json',report);print('SELECTIVE_REPLAY '+json.dumps(report),flush=True)
if __name__=='__main__':run(*sys.argv[1:4])
