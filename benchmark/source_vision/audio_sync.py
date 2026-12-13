"""Audio envelope clock alignment; advisory, never certifies synchronization."""
import numpy as np
def feature(rms):
    z=np.log1p(np.asarray(rms,float))
    return np.maximum(0,np.diff(z,prepend=z[0]))
def estimate(a,b,hz=100,max_offset=3,window=30,spacing=180):
    if len(a)<hz*window or len(b)<hz*window:return []
    a,b=feature(a),feature(b);w=round(window*hz);lag=round(max_offset*hz)
    anchors=[]
    for mid in range(w//2+lag,min(len(a),len(b))-w//2-lag,max(w,round(spacing*hz))):
        s=mid-w//2;e=s+w;x=a[s:e];x=x-x.mean();xn=np.linalg.norm(x)
        if xn<1e-8:continue
        scores=[]
        for k in range(-lag,lag+1):
            y=b[s+k:e+k];y=y-y.mean();yn=np.linalg.norm(y)
            scores.append(float(x@y/(xn*yn)) if yn>1e-8 else -1.)
        i=int(np.argmax(scores));k=i-lag
        second=max((v for j,v in enumerate(scores) if abs(j-i)>4),default=-1)
        if scores[i]>=.45 and scores[i]-second>=.06 and abs(k)<lag:
            anchors.append(dict(t=mid/hz,offset=k/hz,correlation=scores[i],margin=scores[i]-second))
    return anchors
def offset_function(anchors):
    if not anchors:return lambda t:0.
    ts=np.asarray([x['t'] for x in anchors]);os=np.asarray([x['offset'] for x in anchors])
    return lambda t:float(np.interp(t,ts,os)) if np.min(np.abs(ts-t))<=240 else 0.
