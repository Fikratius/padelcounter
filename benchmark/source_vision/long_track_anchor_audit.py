"""Development anchor audit: labels are read only to choose windows and grade.
No coordinates, side/winner, or anchor-based rankings enter the tracker."""
import json,sys,math
from pathlib import Path
from collections import defaultdict
from stereo import ROOT,load
from source_clock_track_first import read_windows
from mono_tracks import generate
from mono_identity import chain
from long_image_paths import build,metrics

def grade(marks,paths):
    idx=defaultdict(list)
    for p in paths:
        for q in p['observations']:idx[q['frame']].append(q['uv'])
    correct=wrong=missing=0
    for fr,x,y in marks:
        ps=idx[fr]
        if any(math.dist((x,y),p)<=15 for p in ps):correct+=1
        elif ps:wrong+=1
        else:missing+=1
    return dict(correct=correct,wrong=wrong,missing=missing,marks=len(marks))
def run(a,b,out):
    out.mkdir(parents=True,exist_ok=True)
    ref={**load(ROOT/'real13/anchors.json'),**load(ROOT/'real15/anchors.json')}
    results=[];totals=defaultdict(lambda:defaultdict(int))
    for camera,cam,p,fps in [('panasonic','1',a,50),('gopro','2',b,60000/1001)]:
        items=sorted(ref.items(),key=lambda q:q[1][cam][0][0])
        windows=[(max(0,v[cam][0][0]/fps-.35),v[cam][-1][0]/fps+.35) for _,v in items]
        ws=read_windows(p/f'{camera}-ball.jsonl.gz',windows)
        for (rid,refrow),w in zip(items,ws):
            tr=generate(w,budget=24);old=chain(tr)['chains'];old.sort(key=lambda q:-len(q['observations']))
            strict=build(tr);gap=build(tr,allow_gap=True);contact=build(tr,allow_gap=True,allow_contact=True);marks=refrow[cam]
            raw=[dict(observations=[dict(frame=f['frame'],uv=p[:2]) for f in w for p in f['candidates']])]
            paths={'raw_oracle':raw,'tracklet_oracle':tr,'old_longest':old[:1],'strict_leading':strict['paths'][:1],'strict_oracle':strict['paths'],'gap_leading':gap['paths'][:1],'gap_oracle':gap['paths'],'contact_leading':contact['paths'][:1],'contact_oracle':contact['paths'],'contact_with_local_reserve':contact['paths']+contact['localReserve']}
            scores={k:grade(marks,v) for k,v in paths.items()}
            for k,v in scores.items():
                for j,n in v.items():totals[k][j]+=n
            row=dict(camera=camera,id=rid,scores=scores,strictLeading=strict['paths'][0]['metrics'] if strict['paths'] else None,gapLeading=gap['paths'][0]['metrics'] if gap['paths'] else None,strictRivals=strict['paths'][0]['rivals'] if strict['paths'] else None,contactLeading=contact['paths'][0]['metrics'] if contact['paths'] else None,contactEdges=contact['edges'])
            results.append(row);print('LONG_ANCHOR_WINDOW '+json.dumps(row),flush=True)
    report=dict(rows=results,totals=totals,limitations=['201 historical development marks; known temporal windows, no held-out match. 15 px tolerance at archived source resolution.','Oracle means any retained candidate path; not a selected detection.','Leading paths are selected without mark coordinates; incorrect identity can still occur outside marked frames.','Contact links are unconfirmed; the local reserve preserves fragments that the global length ranking would prune.','No synchronized 3D or scoring.'])
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False));print('LONG_ANCHOR_AUDIT '+json.dumps(report,allow_nan=False),flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
