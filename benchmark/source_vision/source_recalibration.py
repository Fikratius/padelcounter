"""Experimental fixed-camera recalibration from static court landmarks.
Manually read from original Panasonic t=30s and GoPro initial frame.
No ball or score labels used in fitting. Pixel locations approximate.
"""
import json,argparse
from pathlib import Path
import numpy as np
import cv2 as cv
from scipy.optimize import least_squares
from stereo import ROOT,load
from surface_pixel_audit import project
from async_rays import triangulate
from calibration_holdout_audit import pack,unpack

# x across court, y from near glass, z above floor. Exclude ambiguous net
# bottom hidden by front mesh bar, and reflections outside the blue surface.
# Each row: name, nominal 3D, Panasonic px, GoPro px, approx pixel tolerance.
LANDMARKS=[
 ('far_top_left',[0,20,4],[520,107],[493,145],3),
 ('far_top_right',[10,20,4],[978,105],[976,143],3),
 ('near_top_left',[0,0,4],[19,284],[10,506],4),
 ('near_top_right',[10,0,4],[1484,277],[1490,498],4),
 ('near_glass_top_left',[0,0,3],[48,419],[43,635],5),
 ('near_glass_top_right',[10,0,3],[1455,416],[1456,635],5),
 ('far_floor_left',[0,20,0],[522,278],[491,332],5),
 ('far_floor_right',[10,20,0],[980,277],[978,332],5),
 ('near_floor_left',[0,0,0],[109,786],[108,982],7),
 ('near_floor_right',[10,0,0],[1393,787],[1390,983],7),
 ('near_serve_left',[0,3.05,0],[254,612],[236,768],5),
 ('near_serve_right',[10,3.05,0],[1246,616],[1250,771],5),
 ('far_serve_left',[0,16.95,0],[482,315],[469,375],7),
 ('far_serve_right',[10,16.95,0],[1004,315],[1000,375],5),
 ('near_serve_center',[5,3.05,0],[749,614],[740,770],2),
 ('far_serve_center',[5,16.95,0],[751,314],[736,375],2),
 ('net_top_center',[5,10,.88],[751,361],[737,454],3),
 # Independent features on the two back walls, nominal equal 2m panels.
 ('far_top_post_2',[2,20,4],[613,107],[592,145],4),
 ('far_top_post_4',[4,20,4],[703,107],[687,145],4),
 ('far_top_post_6',[6,20,4],[795,107],[783,145],4),
 ('far_top_post_8',[8,20,4],[886,106],[878,143],4),
 ('near_top_post_2',[2,0,4],[302,283],[303,503],4),
 ('near_top_post_4',[4,0,4],[596,281],[594,502],4),
 ('near_top_post_6',[6,0,4],[892,280],[890,502],4),
 ('near_top_post_8',[8,0,4],[1187,279],[1179,500],4),
]
W=np.array([q[1] for q in LANDMARKS],float);S=[np.array([q[i+2] for q in LANDMARKS],float) for i in range(2)]
T=np.array([q[4] for q in LANDMARKS])
def fit(cam,i,mask):
    h=(810,1000)[i];start=pack(cam)
    def residual(p):
        c=unpack(p)
        return np.r_[((project(c,W[mask])-S[i][mask])/T[mask,None]).ravel(),(p[7]-750)/40,(p[8]-h/2)/40,p[9]*2,p[10]*4,(c['C'][2]-(6,7.5)[i])/.75]
    r=least_squares(residual,start,loss='soft_l1',f_scale=1.5,max_nfev=1000)
    return unpack(r.x)
def stats(a):
    return dict(median=float(np.median(a)),rms=float(np.sqrt(np.mean(np.asarray(a)**2))),maximum=float(np.max(a)))
def run(out):
    old=load(ROOT/'calibration.json');old=[{k:np.asarray(v) for k,v in c.items()} for c in old]
    # Hold out the near/far service centers and inner wall posts entirely.
    held=np.array([q[0] in ('near_serve_center','far_serve_center','near_top_post_4','near_top_post_6','far_top_post_4','far_top_post_6') for q in LANDMARKS])
    results=[];new=[]
    for i,c in enumerate(old):
        n=fit(c,i,~held);new.append(n)
        pre=np.linalg.norm(project(c,W)-S[i],axis=1);post=np.linalg.norm(project(n,W)-S[i],axis=1)
        results.append(dict(camera=i,oldTrain=stats(pre[~held]),newTrain=stats(post[~held]),oldHoldout=stats(pre[held]),newHoldout=stats(post[held]),cameraCenter=n['C'].tolist(),rows=[dict(name=q[0],heldOut=bool(held[j]),old=float(pre[j]),new=float(post[j])) for j,q in enumerate(LANDMARKS)]))
    points=[]
    for j in np.where(W[:,2]==0)[0]:
        a=triangulate(S[0][j],S[1][j],old,0,0);b=triangulate(S[0][j],S[1][j],new,0,0)
        if a and b:points.append(dict(name=LANDMARKS[j][0],heldOut=bool(held[j]),world=W[j].tolist(),old=a['xyz'],new=b['xyz'],oldError=float(np.linalg.norm(np.asarray(a['xyz'])-W[j])),newError=float(np.linalg.norm(np.asarray(b['xyz'])-W[j]))))
    report=dict(cameras=results,points=points,landmarks=LANDMARKS,certified=False,limitations=['Manual approximate pixels, nominal court dimensions.','Held-out landmarks are from the same static images; not external surveyed calibration.','No score labels used.'])
    out.mkdir(parents=True,exist_ok=True)
    (out/'calibration-candidate.json').write_text(json.dumps([{k:v.tolist() for k,v in c.items()} for c in new],indent=2))
    (out/'calibration-report.json').write_text(json.dumps(report,indent=2))
    for r in results: print('CAMERA',r['camera'],{k:r[k] for k in ('oldTrain','newTrain','oldHoldout','newHoldout','cameraCenter')})
    for p in points:print('FLOOR',p['name'],p['heldOut'],round(p['old'][2],3),round(p['new'][2],3),round(p['oldError'],3),round(p['newError'],3))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();run(a.out)
