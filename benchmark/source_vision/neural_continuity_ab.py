"""Run causal neural tracking and independent stereo on consecutive detections."""
import sys,json,math
from pathlib import Path
from stereo import ROOT,load,dump
from neural_beam import track,filter_candidates
from mono_stereo import main

def run(ap,bp,out):
    A,B=load(ap),load(bp);root=Path(out);root.mkdir(parents=True,exist_ok=True)
    records={};summary={}
    for d in (A,B):
        cam=d['camera'];records[cam]=[];summary[cam]=[]
        for s in d['segments']:
            r=track(s['frames']);records[cam].append({**s,'result':r})
            live=[q['live'] for q in r['timeline'] if q['live']]
            summary[cam].append(dict(id=s['id'],frames=len(s['frames']),observed=len(r['observed']),predicted=sum(p['predicted'] for p in live),maxPredictionSeconds=max((p['gapSeconds'] for p in live),default=0),ambiguous=r['ambiguous'],hypothesisIds=len(set(p['hypothesisId'] for p in r['observed']))))
    dump(root/'beam-journal.json',records)
    reports={}
    for mode in ('reserve','selected'):
        paths=[]
        for d in (A,B):
            q={**d,'segments':[]}
            for s in records[d['camera']]:
                rows=filter_candidates(s['frames'],s['result'],mode)
                q['segments'].append(dict(id=s['id'],split=s['split'],frames=rows))
            p=root/(mode+'-'+d['camera']+'.json');dump(p,q);paths.append(p)
        dest=root/(mode+'-stereo.json');main(*paths,dest)
        reports[mode]=load(str(dest)+'.audit.json')
    # No anchors in beam generation. Audit after inference.
    refs={**load(ROOT/'real13/anchors.json'),**load(ROOT/'real15/anchors.json')}
    audit={'marks':0,'correct':0,'wrong':0,'missing':0}
    for cam,key in [('panasonic','1'),('gopro','2')]:
        for s in records[cam]:
            pred={p['frame']:p for p in s['result']['observed']}
            for fr,x,y in refs.get(str(s['id']),{}).get(key,[]):
                audit['marks']+=1;p=pred.get(fr)
                if p is None:audit['missing']+=1
                elif math.dist((x,y),(p['x'],p['y']))<=15:audit['correct']+=1
                else:audit['wrong']+=1
    report=dict(summary=summary,monoAudit=audit,stereo={k:v['total'] for k,v in reports.items()},fullMatchPass=False,limitations=['Causal fixed-lag mono hypothesis tracking; stereo association offline.','Predictions during gaps never enter stereo or contacts.','No verified physical identity or score.'])
    dump(root/'continuity-audit.json',report);print('NEURAL_CONTINUITY '+json.dumps(report),flush=True)
if __name__=='__main__':run(*sys.argv[1:4])
