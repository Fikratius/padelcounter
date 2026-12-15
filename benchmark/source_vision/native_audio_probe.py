"""Small acoustic coincidence diagnostic using original Panasonic audio.
No impact classifier or independently calibrated audio/video clock.
Compare candidate windows to deterministic within-clip time offsets.
"""
import argparse,json,math,subprocess
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
def probe(video,start,duration):
    p=subprocess.run(['ffmpeg','-v','error','-ss',str(start),'-i',str(video),'-t',str(duration),'-vn','-ac','1','-ar','16000','-f','f32le','-'],capture_output=True,check=True)
    x=np.frombuffer(p.stdout,dtype='<f4').astype(float)
    if len(x)<640:return [],0
    size,hop=320,80
    rows=np.lib.stride_tricks.sliding_window_view(x,size)[::hop]
    spec=np.abs(np.fft.rfft(rows*np.hanning(size),axis=1))
    # Positive log spectral flux; arbitrary units, robust local normalization.
    band=np.fft.rfftfreq(size,1/16000)>=500
    flux=np.maximum(0,np.diff(np.log1p(spec[:,band]),axis=0,prepend=np.log1p(spec[:1,band]))).sum(axis=1)
    med=np.median(flux);scale=max(1e-8,1.4826*np.median(np.abs(flux-med)))
    z=(flux-med)/scale
    peaks,_=find_peaks(z,height=5,distance=8)
    return [{'t':float(start+(i*hop+size/2)/16000),'strength':float(z[i])} for i in peaks],len(x)
def main(a):
    survey=json.loads(a.survey.read_text());cal=json.loads(a.calibration.read_text())
    # Calibration is a camera pose; use camera center as approximate mic
    # position only for a propagation-delay sensitivity calculation.
    cam=cal[0] if isinstance(cal,list) else cal.get('panasonic',{})
    if 'C' not in cam:raise ValueError('missing source camera center')
    center=np.asarray(cam['C'],float)
    out=[]
    for r in survey['results']:
        if r['status']!='net_contact_hypothesis':continue
        n=r['models']['net'];t=r['contactTime'];p=np.asarray(n['xyz'])
        delay=float(np.linalg.norm(p-center)/343)
        expected=t+delay
        start=max(0,expected-1.0);peaks,samples=probe(a.video,start,2.0)
        times=[expected]+[expected+d for d in (-.6,-.4,-.2,.2,.4,.6)]
        counts=[sum(abs(e['t']-q)<=.055 for e in peaks) for q in times]
        out.append(dict(t=t,expectedAudioTime=expected,approxPropagationDelay=delay,counts=counts,peaks=peaks,samples=samples))
    report=dict(results=out,candidateCoincidence=sum(r['counts'][0]>0 for r in out),controlCoincidence=sum(x>0 for r in out for x in r['counts'][1:]),controlWindows=sum(len(r['counts'])-1 for r in out),limitations=['Original source-camera audio only, not device microphones.','Camera center is approximate microphone position; audio-video clock uncalibrated.','Spectral flux transient is not a classified racket/net/floor sound.','Small selected sample and nearby controls; no precision or causal scoring claim.'],scoreEligible=False)
    a.out.write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='results'})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('video','survey','calibration','out'):p.add_argument(k,type=Path)
    main(p.parse_args())
