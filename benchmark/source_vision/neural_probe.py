"""Research-only external TrackNet A/B on source Panasonic marked frame IDs.
Labels supply evaluation sample IDs only; coordinates never enter inference.
No upstream model implementation or weights are redistributed.
"""
import argparse,hashlib,importlib,sys,types,json,math,time
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from pixels import candidates
from stereo import ROOT,load

def model_from(upstream,weights):
    # Load external submodule without importing its unrelated full pipeline.
    package=types.ModuleType('padex');package.__path__=[str(upstream/'src/padex')];sys.modules['padex']=package
    ball=importlib.import_module('padex.tracking.ball')
    model=ball._build_tracknet()
    state=torch.load(weights,map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True);model.eval()
    return model,ball.TrackNetBallDetectionStrategy._postprocess
def main(video,upstream,weights,out):
    cv.setNumThreads(1);torch.set_num_threads(3);torch.set_num_interop_threads(1)
    model,post=model_from(upstream,weights)
    dummy=types.SimpleNamespace(INFER_W=640,INFER_H=360,HEATMAP_THRESHOLD=127)
    # Construct a list of sample frame IDs; reference coordinates are not retained.
    sample={}
    for folder in ('real13','real15'):
        a=load(ROOT/f'{folder}/anchors.json')
        for rid,cams in a.items():
            for f,*_ in cams['1']:sample[int(f)]=(folder,rid)
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened():raise RuntimeError('video cannot decode')
    fps=cap.get(cv.CAP_PROP_FPS);w=int(cap.get(cv.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    if abs(fps-50)>.01 or (w,h)!=(3626,1960):raise RuntimeError(f'unexpected format {fps} {w} {h}')
    results=[];start=time.perf_counter()
    # Group neighboring samples; each prediction uses three real consecutive frames.
    ordered=sorted(sample);groups=[]
    for f in ordered:
        if not groups or f-groups[-1][-1]>15:groups.append([f])
        else:groups[-1].append(f)
    for group in groups:
        first=max(0,group[0]-2);last=group[-1]+1
        cap.set(cv.CAP_PROP_POS_FRAMES,first)
        if abs(cap.get(cv.CAP_PROP_POS_FRAMES)-first)>.01:raise RuntimeError('seek mismatch')
        buf={}
        for i in range(first,last+1):
            ok,frame=cap.read()
            if not ok:break
            buf[i]=cv.resize(frame,(1500,810),interpolation=cv.INTER_AREA)
        for f in group:
            folder,rid=sample[f];row=dict(frame=f,split=folder,id=int(rid),neural=None,classic=[])
            if all(k in buf for k in (f-2,f-1,f)):
                ims=[cv.resize(buf[k],(640,360)) for k in (f,f-1,f-2)]
                x=np.concatenate(ims,axis=2).astype(np.float32)/255
                with torch.inference_mode():
                    y=model(torch.from_numpy(x.transpose(2,0,1).copy()).unsqueeze(0))
                    heat=y.argmax(dim=1).squeeze().cpu().numpy().reshape(360,640).astype(np.uint8)
                u,v,confidence=post(dummy,heat,(810,1500,3))
                if u is not None:row['neural']=[u,v,confidence]
            if all(k in buf for k in (f-1,f,f+1)):row['classic'],_=candidates(buf[f-1],buf[f],buf[f+1])
            results.append(row)
        print('NEURAL_PROGRESS '+json.dumps({'processed':len(results),'total':len(sample)}),flush=True)
    cap.release()
    out.mkdir(parents=True,exist_ok=True)
    (out/'predictions.json').write_text(json.dumps(results))
    refs={}
    for folder in ('real13','real15'):
        for rid,cams in load(ROOT/f'{folder}/anchors.json').items():
            for f,x,y in cams['1']:refs[int(f)]=(x,y)
    summary={}
    for key in ('all','real13','real15'):
        rs=[r for r in results if key=='all' or r['split']==key];m={'marks':len(rs)}
        for name in ('neural','classic_top1','classic_oracle','fused_oracle'):
            q={'correct':0,'wrong':0,'missing':0}
            for r in rs:
                p=r['neural'];c=r['classic']
                if name=='neural':items=[p] if p else []
                elif name=='classic_top1':items=c[:1]
                elif name=='classic_oracle':items=c
                else:items=c+([p] if p else [])
                gt=refs[r['frame']]
                if not items:q['missing']+=1
                elif min(math.dist(gt,v[:2]) for v in items)<=15:q['correct']+=1
                else:q['wrong']+=1
            m[name]=q
        summary[key]=m
    sha=hashlib.sha256(weights.read_bytes()).hexdigest()
    report={'model':'Padex TrackNet published v0.1.0','weights_sha256':sha,'upstream_commit':'d1b95137ea559ea0150939faf7232a9eb884d590','seconds':time.perf_counter()-start,'summary':summary,'limitations':['Single camera Panasonic only; previously inspected anchors, all visible, no negatives.','Classical oracle is candidate availability, not comparable to top-one precision.','Frame IDs selected from annotation; pixels and labels are separate until evaluation.','No inferred points or full match claim.','GPL-3 external benchmark, weight licensing requires separate review before commercial use.']}
    (out/'report.json').write_text(json.dumps(report,indent=2));print('NEURAL_AB '+json.dumps(report),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('upstream',type=Path);p.add_argument('weights',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.video,a.upstream,a.weights,a.out)
