"""Independent long-image-path pilot on fixed, label-free real-video windows."""
import json,sys
from pathlib import Path
from source_clock_track_first import read_windows
from mono_tracks import generate
from long_image_paths import build,summary

def run(a,b,out):
    out.mkdir(parents=True,exist_ok=True)
    windows=[(10+350*i,14+350*i) for i in range(12)]
    report={}
    for cam,p in [('panasonic',a),('gopro',b)]:
        ws=read_windows(p/f'{cam}-ball.jsonl.gz',windows);rows=[];details=[]
        for (start,end),w in zip(windows,ws):
            tr=generate(w,budget=12)
            strict=build(tr);gap=build(tr,allow_gap=True);contact=build(tr,allow_gap=True,allow_contact=True)
            row=dict(start=start,end=end,frames=len(w),tracklets=len(tr),longestFragment=max((t['end']-t['start'] for t in tr),default=0.),strict=summary(strict['paths']),gap=summary(gap['paths']),strictEdges=strict['edges'],gapEdges=gap['edges'],contact=summary(contact['paths']),contactEdges=contact['edges'])
            rows.append(row);details.append(dict(start=start,strict=strict,gap=gap,contact=contact))
            print('LONG_IMAGE_WINDOW '+json.dumps(dict(camera=cam,**row)),flush=True)
        report[cam]=rows
        (out/f'{cam}-paths.json').write_text(json.dumps(details,allow_nan=False))
    report['limitations']=['12 fixed four-second windows per camera, not whole match or full rallies.','Measured means a candidate pixel, not independently verified ball identity.','Overlap links share at least three consistent measurements; model-gap links are hypotheses and never add observed pixels.','Contact links are unconfirmed. The full local reserve is stored separately so long-path pruning cannot discard it.','No cross-camera fusion, labels, score or actual product camera imagery.']
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('LONG_IMAGE_PILOT '+json.dumps(report,allow_nan=False),flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
