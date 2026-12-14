"""Static court geometry A/B; no ball or score labels in calibration.
Source frames are Panasonic 30s and original GoPro initial frame.
Holdouts share the same manual image annotation; not a survey certificate.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from source_recalibration import LANDMARKS,pack,unpack,stats
from stereo import ROOT,load
from surface_pixel_audit import project
from async_rays import triangulate

# Reinspection of enlarged landmarks. The left far service end in GoPro
# is obscured by a light fixture. Boundary of blue material is ambiguous.
marks=[list(q) for q in LANDMARKS]
updates={
 'near_serve_left':([252,612],[239,768]),
 'near_serve_right':([1241,616],[1246,770]),
 'far_serve_left':([494,315],[469,375]),
 'far_serve_right':([1000,316],[998,375]),
 'near_serve_center':([748,616],[740,772]),
 'far_serve_center':([751,316],[736,375]),
}
for r in marks:
 if r[0] in updates:r[2],r[3]=updates[r[0]]
marks.extend([
 ['far_glass_top_left',[0,20,3],[521,151],[495,193],4],
 ['far_glass_top_right',[10,20,3],[977,151],[976,193],4],
 ['near_glass_top_2',[2,0,3],[329,419],[319,636],5],
 ['near_glass_top_4',[4,0,3],[603,419],[599,636],5],
 ['near_glass_top_6',[6,0,3],[887,419],[882,636],5],
 ['near_glass_top_8',[8,0,3],[1168,418],[1160,636],5],
])
W=np.array([q[1] for q in marks],float);S=[np.array([q[i+2] for q in marks],float) for i in range(2)];T=np.array([q[4] for q in marks])
held=np.array([q[0] in ('near_serve_center','far_serve_center','near_top_post_4','far_top_post_4','near_glass_top_6','far_glass_top_right','net_top_center') for q in marks])
ambiguous=np.array([q[0].startswith(('near_floor','far_floor')) or q[0]=='far_serve_left' for q in marks])

def fit(c,i,variant):
 mask=~held&~ambiguous;h=(810,1000)[i];start=pack(c)
 # 11 params, fixed equal focal length. Vary distortion model and height prior.
 active=np.arange(11) if variant!='pinhole' else np.arange(9)
 if variant=='pinhole':start[9:]=0
 def compose(x):
  p=start.copy();p[active]=x;return p
 def residual(x):
  p=compose(x);z=unpack(p)
  prior=(z['C'][2]-(6,7.5)[i])/(.35 if variant=='height_prior' else .75)
  return np.r_[((project(z,W[mask])-S[i][mask])/T[mask,None]).ravel(),(p[7]-750)/40,(p[8]-h/2)/40,p[9]*2,p[10]*4,prior]
 p=compose(least_squares(residual,start[active],loss='soft_l1',f_scale=1.5,max_nfev=1000).x)
 return unpack(p)
def evaluate(cams):
 r=[]
 for i,c in enumerate(cams):
  e=np.linalg.norm(project(c,W)-S[i],axis=1)
  r.append(dict(camera=i,train=stats(e[~held&~ambiguous]),holdout=stats(e[held]),ambiguous=stats(e[ambiguous]),center=c['C'].tolist(),rows=[dict(name=q[0],err=float(e[j]),held=bool(held[j]),ambiguous=bool(ambiguous[j])) for j,q in enumerate(marks)]))
 stereo=[]
 for j in np.where(held)[0]:
  q=triangulate(S[0][j],S[1][j],cams,0,0)
  if q:stereo.append(dict(name=marks[j][0],world=W[j].tolist(),xyz=q['xyz'],error=float(np.linalg.norm(np.asarray(q['xyz'])-W[j])),zError=float(q['xyz'][2]-W[j][2]),gap=q['sep']))
 return dict(cameras=r,stereo=stereo,stereoError=stats([p['error'] for p in stereo]),verticalError=stats([abs(p['zError']) for p in stereo]))

def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args()
 old=[{k:np.asarray(v) for k,v in c.items()} for c in load(ROOT/'calibration.json')]
 variants={'legacy':old}
 for v in ('radial','pinhole','height_prior'):variants[v]=[fit(c,i,v) for i,c in enumerate(old)]
 results={k:evaluate(v) for k,v in variants.items()}
 a.out.mkdir(parents=True,exist_ok=True)
 for k,v in variants.items():
  (a.out/(k+'.json')).write_text(json.dumps([{key:val.tolist() for key,val in c.items()} for c in v],indent=2))
 (a.out/'court-ab.json').write_text(json.dumps(dict(landmarks=marks,results=results,certified=False),indent=2))
 for k,r in results.items():
  print(k,'held RMS',[round(c['holdout']['rms'],2) for c in r['cameras']],'stereo RMS',round(r['stereoError']['rms'],3),'vertical RMS',round(r['verticalError']['rms'],3))
  print([(p['name'],round(p['error'],3),round(p['zError'],3)) for p in r['stereo']])
if __name__=='__main__':main()
