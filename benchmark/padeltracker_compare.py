"""Shared frame-level model comparison for PadelTracker100.
Models produce {frame,x,y} in original zero-based video pixel coordinates.
Missing or multi-ball reference frames are reported, not silently guessed.
"""
import re,math,json,argparse
from pathlib import Path
from collections import Counter
from ball_metrics import evaluate

def evaluate_video(labels,result,match_id,expected_frames,*,frame_number_offset=0):
    if frame_number_offset not in (0,1):raise ValueError('unsupported explicit filename offset')
    imgs=labels['images'];by_index={};ids=set()
    for i in imgs:
        m=re.fullmatch(r'frame_(\d+)\.png',Path(i['file_name']).name,re.I)
        if not m:raise ValueError('unrecognized frame naming convention')
        k=int(m[1])-frame_number_offset
        if k<0 or k>=expected_frames or k in by_index or i['id'] in ids:raise ValueError('invalid or duplicate frame index')
        by_index[k]=i['id'];ids.add(i['id'])
    categories={c['id'] for c in labels['categories'] if c['name'].strip().lower() in {'ball','sports ball','padel ball','tennis ball'}}
    if len(categories)!=1:raise ValueError('expected one explicit ball category')
    counts=Counter(a['image_id'] for a in labels['annotations'] if a['category_id'] in categories)
    if set(counts)-ids:raise ValueError('ball label outside image manifest')
    sampled=result['sampled'];sample_set=set(sampled)
    if len(sample_set)!=len(sampled) or any(not isinstance(k,int) or not 0<=k<expected_frames for k in sampled):raise ValueError('invalid sampled frame list')
    ambiguous={k for k in sampled if k in by_index and counts[by_index[k]]>1}
    missing=sample_set-by_index.keys()
    eligible=sample_set-ambiguous-missing
    sample_ids={by_index[k] for k in eligible}
    sub={**labels,'images':[i for i in imgs if i['id'] in sample_ids],'annotations':[a for a in labels['annotations'] if a['image_id'] in sample_ids]}
    rows={}
    for name,p in result['predictions'].items():
        seen=set();frames=[]
        for q in p:
            k=q['frame']
            if k not in sample_set or k in seen or not all(math.isfinite(q[v]) for v in ('x','y')):raise ValueError('invalid prediction frame')
            seen.add(k)
            if k in eligible:frames.append({'image_id':by_index[k],'x':q['x'],'y':q['y']})
        pred={'matchId':match_id,'clockId':'original-frame-index','frames':frames}
        rows[name]={'totalPredictions':len(p),'excludedPredictions':len(p)-len(frames),'thresholds':[evaluate(sub,pred,match_id=match_id,clock_id='original-frame-index',tolerance=t,complete_labels=False) for t in (5,10,15)]}
    return {'frameNumberOffset':frame_number_offset,'clockBasis':'explicit original frame filenames; visual alignment check still required','referenceImageCount':len(by_index),'missingReferenceFramesTotal':expected_frames-len(by_index),'sampledFrames':len(sampled),'eligibleSampledFrames':len(eligible),'missingSampledFrames':sorted(missing),'ambiguousSampledFrames':sorted(ambiguous),'metrics':rows}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('labels',type=Path);p.add_argument('predictions',type=Path);p.add_argument('output',type=Path);p.add_argument('--match-id',required=True);p.add_argument('--expected-frames',type=int,required=True);p.add_argument('--frame-number-offset',type=int,default=0);a=p.parse_args()
    result=evaluate_video(json.loads(a.labels.read_text()),json.loads(a.predictions.read_text()),a.match_id,a.expected_frames,frame_number_offset=a.frame_number_offset)
    a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result))
