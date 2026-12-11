#!/usr/bin/env python3
"""Evaluate event spotting on independently annotated, identical video clocks.
Input JSON: {"matchId": "...", "clockId":"...", "complete":true,
"events":[{"kind":"serve","t":1.2,"side":-1}, ...]}.
Predictions must not be derived from reference labels.
"""
import argparse,json,math
from pathlib import Path

def evaluate(ref,pred,tol=.5,kind="serve"):
    if not ref.get("matchId") or not ref.get("clockId") or any(ref.get(k)!=pred.get(k) for k in ("matchId","clockId")):
        raise ValueError("match or clock mismatch")
    if not math.isfinite(tol) or tol<0: raise ValueError("invalid tolerance")
    def events(doc):
        rows=[e for e in doc["events"] if e["kind"]==kind]
        if any(not isinstance(e["t"],(int,float)) or not math.isfinite(e["t"]) or e["t"]<0 for e in rows): raise ValueError("invalid time")
        return sorted(rows,key=lambda e:e["t"])
    a,b=events(ref),events(pred)
    # Ordered dynamic programming: maximize one-to-one matches then minimize time error.
    # Side accuracy is measured separately, not used to select matches.
    n,m=len(a),len(b)
    dp=[[ (0,0.) for _ in range(m+1)] for _ in range(n+1)]
    back={}
    for i in range(1,n+1):
        for j in range(1,m+1):
            options=[(dp[i-1][j],"a"),(dp[i][j-1],"b")]
            err=abs(a[i-1]["t"]-b[j-1]["t"])
            if err<=tol:
                k,c=dp[i-1][j-1];options.append(((k+1,c-err),"match"))
            dp[i][j],back[i,j]=max(options,key=lambda x:x[0])
    pairs=[];i,j=n,m
    while i and j:
        move=back[i,j]
        if move=="match":pairs.append((a[i-1],b[j-1]));i-=1;j-=1
        elif move=="a":i-=1
        else:j-=1
    tp=len(pairs);known=[(x,y) for x,y in pairs if x.get("side") in (-1,1)]
    complete=ref.get("complete") is True
    precision=tp/m if m and complete else None
    recall=tp/n if n else None
    return {"reference":n,"predictions":m,"matched":tp,"missed":n-tp,"unmatchedPredictions":m-tp,
            "precision":precision,"recall":recall,"f1":2*tp/(n+m) if complete and n+m else None,
            "sideAccuracy":sum(x.get("side")==y.get("side") for x,y in known)/len(known) if known else None,
            "meanTimeError":sum(abs(x["t"]-y["t"]) for x,y in pairs)/tp if tp else None,
            "referenceComplete":complete,"fullMatchEligible":complete and pred.get("complete") is True,
            "toleranceSeconds":tol,"kind":kind}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("reference",type=Path);p.add_argument("predictions",type=Path);p.add_argument("--tolerance",type=float,default=.5);p.add_argument("--kind",default="serve");a=p.parse_args()
    print(json.dumps(evaluate(json.loads(a.reference.read_text()),json.loads(a.predictions.read_text()),a.tolerance,a.kind),indent=2))
