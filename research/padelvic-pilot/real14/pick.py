import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, wave, json, glob
from scipy.signal import butter,sosfiltfilt,find_peaks
from pathlib import Path
w=wave.open('real14/audio1.wav'); y=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(float)/32768
n=w.getframerate(); x=sosfiltfilt(butter(3,[650,3600],fs=n,btype='bandpass',output='sos'),y)
grain=n//200; rms=np.sqrt(np.mean(x[:len(x)//grain*grain].reshape(-1,grain)**2,axis=1))
p,meta=find_peaks(rms,height=max(.012,np.quantile(rms,.988)*.72),distance=43,prominence=.009)
times=p*.005+1053
groups=[]
for s in times:
 if not groups or s-groups[-1][-1]>2.5:groups.append([s])
 else:groups[-1].append(s)
z=[]
for q in groups:
 if len(q)<3 or q[-1]-q[0]>28 or not (1055<q[0]<q[-1]<1378):continue
 z.append({'id':100+len(z)+1,'start':round(q[0]-.6,3),'end':round(q[-1]+.65,3),'impact_candidates':[round(t,3) for t in q], 'split':'development' if q[-1]<1200 else 'holdout'})
Path('real14/cases.json').write_text(json.dumps(z,indent=2))
for r in z:print(r)
