"""Raw per-camera candidate continuity, plus independent 2D tracklets at fixed sample windows.
No stereo / winners are used for independent tracklet selection."""
import gzip,json,sys
from pathlib import Path
from mono_tracks import generate
def audit(file):
    frames=nonempty=run=longest=runs=0
    windows=[[] for _ in range(12)]
    last=-1
    with gzip.open(file,'rt') as f:
        for line in f:
            q=json.loads(line);i=q['frame'];t=q['t'];ball=q['ball']
            if i!=last+1:raise ValueError('nonconsecutive raw camera clock')
            last=i;frames+=1;nonempty+=bool(ball)
            if ball:
                if not run:runs+=1
                run+=1;longest=max(longest,run)
            else:run=0
            k=int(t//350)
            if k<12 and 0<=t-k*350-10<1.0:windows[k].append(dict(frame=i,t=t,candidates=ball))
    results=[]
    for w in windows:
        if len(w)<6:continue
        tracks=generate(w,budget=12)
        covered=set(p['frame'] for tr in tracks for p in tr['observations'])
        results.append(dict(start=w[0]['t'],frames=len(w),tracklets=len(tracks),covered=len(covered),longestHits=max((len(t['observations']) for t in tracks),default=0)))
    return dict(frames=frames,nonempty=nonempty,nonemptyRuns=runs,longestNonemptyRun=longest,independent2DSampled=results,identityCertified=False)
if __name__=='__main__':
    report={k:audit(Path(p)/f'{k}-ball.jsonl.gz') for k,p in zip(('panasonic','gopro'),sys.argv[1:3])}
    report['limitations']=['Candidate availability is not verified ball recall. Independent 2D tracklets evaluated in fixed 1 s windows, not the entire match.']
    Path(sys.argv[3]).write_text(json.dumps(report,indent=2));print('SOURCE_2D '+json.dumps(report))
