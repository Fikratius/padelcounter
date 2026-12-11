#!/usr/bin/env python3
"""Independent frame-level ball benchmark for PadelTracker100 COCO labels.
Predictions: JSON {matchId, clockId, frames:[{image_id,x,y}, ...]}.
One predicted ball center per frame; omitted frames count as abstentions.
No inferred negatives from absent labels unless --complete-labels is explicit.
"""
import argparse,json,math
from pathlib import Path

def evaluate(labels,predictions,*,match_id,clock_id,tolerance=15.,complete_labels=False):
    if predictions.get("matchId")!=match_id or predictions.get("clockId")!=clock_id:
        raise ValueError("match or clock mismatch")
    if not math.isfinite(tolerance) or tolerance<=0: raise ValueError("invalid tolerance")
    ids=[x["id"] for x in labels["images"]]
    if len(set(ids))!=len(ids): raise ValueError("duplicate image ids")
    universe=set(ids)
    categories={c["id"] for c in labels["categories"] if c["name"].strip().lower() in {"ball","sports ball","padel ball","tennis ball"}}
    if len(categories)!=1: raise ValueError("expected exactly one explicit ball category")
    ref={}
    for a in labels["annotations"]:
        if a["category_id"] not in categories: continue
        i=a["image_id"]
        if i not in universe or i in ref: raise ValueError("unknown or duplicate ball image id")
        x,y,w,h=a["bbox"]
        if not all(map(math.isfinite,(x,y,w,h))) or w<=0 or h<=0: raise ValueError("invalid bbox")
        ref[i]=(x+w/2,y+h/2)
    pred={}
    for p in predictions["frames"]:
        i=p["image_id"]
        if i not in universe or i in pred: raise ValueError("unknown or duplicate prediction image id")
        x,y=p["x"],p["y"]
        if not all(map(math.isfinite,(x,y))): raise ValueError("invalid prediction")
        pred[i]=(x,y)
    errors=[math.dist(ref[i],pred[i]) for i in ref.keys() & pred.keys()]
    tp=sum(e<=tolerance for e in errors)
    n,m=len(ref),len(pred)
    return {"matchId":match_id,"clockId":clock_id,"frames":len(ids),"positiveFrames":n,
            "predictions":m,"matched":tp,"missed":n-tp,"unmatchedPredictions":m-tp,
            "recall":tp/n if n else None,"precision":tp/m if complete_labels and m else None,
            "f1":2*tp/(n+m) if complete_labels and n+m else None,
            "meanCenterErrorPx":sum(errors)/len(errors) if errors else None,
            "comparedCenters":len(errors),"unknownLabelPredictions":len(pred.keys()-ref.keys()),
            "tolerancePx":tolerance,"referenceComplete":complete_labels}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels",type=Path);p.add_argument("predictions",type=Path)
    p.add_argument("--match-id",required=True);p.add_argument("--clock-id",required=True)
    p.add_argument("--tolerance",type=float,default=15.);p.add_argument("--complete-labels",action="store_true")
    a=p.parse_args()
    print(json.dumps(evaluate(json.loads(a.labels.read_text()),json.loads(a.predictions.read_text()),
        match_id=a.match_id,clock_id=a.clock_id,tolerance=a.tolerance,complete_labels=a.complete_labels),indent=2))
