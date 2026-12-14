"""Deterministic 80ms artificial hiding of real neural detections.
Reference marks used only after all predictions are saved.
No claim that artificial masking reproduces player-specific occlusions.
"""
import json,sys,math
from stereo import ROOT,load,dump
from neural_beam import track
def run(ap,bp,out):
    all_rows=[]
    for d in map(load,(ap,bp)):
        for s in d['segments']:
            fs=s['frames'];t0=fs[0]['t']
            # Four phase offsets, chosen before opening annotation. Every
            # 500 ms after startup hide 80 ms in one camera independently.
            for phase in (.18,.28,.38,.48):
                masked={f['frame'] for f in fs if f['t']-t0>=phase and (f['t']-t0-phase)%0.5<.08}
                a=track(fs);b=track([{**f,'detections':[]} if f['frame'] in masked else f for f in fs])
                all_rows.append(dict(camera=d['camera'],id=s['id'],phase=phase,masked=sorted(masked),baseline=a,occluded=b))
    dump(out,all_rows)
    refs={**load(ROOT/'real13/anchors.json'),**load(ROOT/'real15/anchors.json')};rows=[]
    totals=dict(maskedMarks=0,forecast=0,forecastAt5=0,forecastAt15=0,observedInMask=0,unmaskedMarks=0,unmaskedCorrect=0,unmaskedWrong=0,unmaskedMissing=0,maskRuns=0,comparableRuns=0,sameHypothesis=0)
    for r in all_rows:
        key='1' if r['camera']=='panasonic' else '2';masked=set(r['masked'])
        pred={f['frame']:f for f in r['occluded']['observed']};live={f['frame']:f['live'] for f in r['occluded']['timeline']}
        assert not masked.intersection(pred), 'hidden observation published'
        q={k:0 for k in totals}
        q['observedInMask']=len(masked.intersection(pred))
        for f,x,y in refs.get(str(r['id']),{}).get(key,[]):
            if f in masked:
                q['maskedMarks']+=1;p=live.get(f)
                if p and p['predicted']:
                    q['forecast']+=1;e=math.dist((x,y),p['uv'])
                    q['forecastAt5']+=int(e<=5);q['forecastAt15']+=int(e<=15)
            else:
                q['unmaskedMarks']+=1;p=pred.get(f)
                if p is None:q['unmaskedMissing']+=1
                elif math.dist((x,y),(p['x'],p['y']))<=15:q['unmaskedCorrect']+=1
                else:q['unmaskedWrong']+=1
        runs=[]
        for f in sorted(masked):
            if not runs or f!=runs[-1][-1]+1:runs.append([f])
            else:runs[-1].append(f)
        for group in runs:
            q['maskRuns']+=1
            first,last=group[0],group[-1]
            a=[p for f,p in pred.items() if first-5<=f<first]
            b=[p for f,p in pred.items() if last<f<=last+5]
            if not a or not b:continue
            q['comparableRuns']+=1
            q['sameHypothesis']+=int(a[-1]['hypothesisId']==b[0]['hypothesisId'])
        rows.append(dict(camera=r['camera'],id=r['id'],phase=r['phase'],**q))
        for k in totals:totals[k]+=q[k]
    report=dict(total=totals,rows=rows,limitations=['Same marked frames repeated across artificial mask phases; counts are not independent samples.','Forecast accuracy measured separately, never counts as observed contact.','Same hypothesis ID is not proof of actual physical identity.','No true player occlusion ground truth or full score.'])
    dump(str(out)+'.audit.json',report);print('NEURAL_OCCLUSION '+json.dumps(report),flush=True)
if __name__=='__main__':run(*sys.argv[1:4])
