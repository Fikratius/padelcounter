"""Re-use court landmarks from research/padelvic-pilot/calib.py.
No ball observations are used to optimize camera geometry.
Holdout is internal to the old manual landmark set, not certified calibration.
"""
import json,argparse
from pathlib import Path
import numpy as np
import cv2 as cv
from scipy.optimize import least_squares
from stereo import ROOT,load
from surface_pixel_audit import project
from async_rays import triangulate
WORLD=np.array([[0,20,4],[10,20,4],[0,0,4],[10,0,4],[0,0,3],[10,0,3],[5,10,.88],[5,10,0],[5,3.05,0],[5,16.95,0],[0,3.05,0],[10,3.05,0],[0,16.95,0],[10,16.95,0]],float)
SCREEN=[np.array(x,float) for x in [[[517,108],[980,106],[20,284],[1484,277],[48,419],[1455,416],[751,361],[751,416],[749,614],[751,314],[235,612],[1263,615],[472,313],[1026,314]],[[493,144],[979,141],[15,504],[1490,494],[46,638],[1457,634],[735,453],[736,511],[743,770],[735,374],[195,768],[1296,770],[463,372],[1009,375]]]]
def pack(c):
    return np.r_[c['r'],c['t'],c['K'][0][0],c['K'][0][2],c['K'][1][2],c['D'][:2]]
def unpack(p):
    r,t=p[:3],p[3:6];R=cv.Rodrigues(r)[0]
    return dict(r=r,t=t,K=np.array([[p[6],0,p[7]],[0,p[6],p[8]],[0,0,1.]]),D=np.array([p[9],p[10],0,0,0]),R=R,C=-R.T@t)
def refit(cam,i,mask):
    h=(810,1000)[i];start=pack(cam)
    def err(p):return np.r_[(project(unpack(p),WORLD[mask])-SCREEN[i][mask]).ravel(),(p[7]-750)/25,(p[8]-h/2)/25,p[9]*4,p[10]*10]
    return unpack(least_squares(err,start,loss='soft_l1',f_scale=3,max_nfev=500).x)
def summary(xs):
    return dict(median=float(np.median(xs)),maximum=float(np.max(xs)),rms=float(np.sqrt(np.mean(np.asarray(xs)**2))))
def run():
    cams=load(ROOT/'calibration.json')
    cal=[{k:np.asarray(v) for k,v in c.items()} for c in cams]
    out=[]
    for i,c in enumerate(cal):
        residuals=np.linalg.norm(project(c,WORLD)-SCREEN[i],axis=1);held=[]
        for j in range(len(WORLD)):
            mask=np.arange(len(WORLD))!=j;fit=refit(c,i,mask)
            held.append(float(np.linalg.norm(project(fit,WORLD[j:j+1])[0]-SCREEN[i][j])))
        out.append(dict(camera=i,fitPixels=summary(residuals),holdoutPixels=summary(held),floorFitPixels=summary(residuals[7:]),floorHoldoutPixels=summary(held[7:]),residuals=residuals.tolist(),holdout=held))
    floor=[]
    for j in range(7,len(WORLD)):
        q=triangulate(SCREEN[0][j],SCREEN[1][j],cal,0,0)
        if q:floor.append(dict(world=WORLD[j].tolist(),xyz=q['xyz'],gap=q['sep'],height=q['xyz'][2]))
    return dict(cameras=out,floorLandmarkStereo=floor,calibrationCertified=False,source='existing manually marked court landmarks')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args()
    q=run();a.out.write_text(json.dumps(q,indent=2));print(json.dumps(q))
