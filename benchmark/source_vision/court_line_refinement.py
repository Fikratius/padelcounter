"""Refine visible painted line centers, without using moving ball data.
Held-out point landmarks on the same painted lines are correlated with
training line evidence and must not be interpreted as independent tests.
"""
import argparse,json
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from court_recalibration_ab import W,S,T,held,ambiguous,evaluate,marks
from source_recalibration import pack,unpack
from surface_pixel_audit import project
from court_joint_calibration import batch_triangulation
from stereo import load

# Image strips chosen from visibly unobstructed parts of white lines.
# y or x seed endpoints, avoiding players, front vertical frame bars,
# lights and the painted center/service line intersection.
STRIPS=[
 [('near_service',[(420,613,575,614),(660,614,720,615),(1010,616,1110,616)]),
  ('far_service',[(545,315,585,315),(690,315,723,315),(915,315,970,315)]),
  ('center',[(750,437,749,575),(751,320,751,350)])],
 [('near_service',[(380,769,560,770),(650,771,711,771),(1070,771,1120,771)]),
  ('far_service',[(530,375,570,375),(660,375,707,375),(855,375,949,375)]),
  ('center',[(738,520,740,620),(740,650,741,730)])]
]
WORLD={'near_service':[[0,3.05,0],[10,3.05,0]],'far_service':[[0,16.95,0],[10,16.95,0]],'center':[[5,3.05,0],[5,16.95,0]]}

def strip_centers(im,segment):
    x,y,x2,y2=segment;a=np.array([x,y],float);b=np.array([x2,y2],float)
    v=b-a;v/=np.linalg.norm(v);normal=np.array([-v[1],v[0]])
    # Whiteness separates paint from blue floor. Sample at quarter pixels.
    im=im.astype(np.float32);wh=np.min(im,axis=2)-.35*(np.max(im,axis=2)-np.min(im,axis=2))
    t=np.arange(3,np.linalg.norm(b-a)-2,4.0);d=np.arange(-7,7.01,.25)
    pts=a+t[:,None,None]*v+ d[None,:,None]*normal
    values=cv.remap(wh,pts[:,:,0].astype(np.float32),pts[:,:,1].astype(np.float32),cv.INTER_LINEAR)
    out=[]
    for p,r in zip(pts,values):
        bg=np.median(np.r_[r[:8],r[-8:]]);peak=r.max();k=int(r.argmax())
        if peak-bg<35 or k<8 or k>=len(d)-8:continue
        weights=np.maximum(0,r-bg-.40*(peak-bg));weights[np.abs(d-d[k])>4]=0
        if weights.sum()<=0:continue
        out.append(np.sum(p*weights[:,None],axis=0)/weights.sum())
    if len(out)<8:return np.empty((0,2))
    out=np.asarray(out)
    # robust local straight line rejection, keep real centers not fitted points
    local=(out-a)@normal;along=(out-a)@v
    coef=np.polyfit(along,local,1);res=np.abs(local-np.polyval(coef,along))
    return out[res<=max(.7,3*np.median(res))]

def signed_line_error(c,points,name):
    q=project(c,np.array(WORLD[name],float));v=q[1]-q[0]
    return np.cross(v,points-q[0])/np.linalg.norm(v)

def run(base,images,out):
    cams=[{k:np.asarray(v) for k,v in c.items()} for c in load(base)]
    lines=[];counts=[]
    for i,name in enumerate(('panasonic','gopro')):
        im=cv.imread(str(images/(name+'.jpg')));assert im is not None
        bank={}
        for kind,strips in STRIPS[i]:
            p=np.concatenate([strip_centers(im,s) for s in strips])
            bank[kind]=p;counts.append(dict(camera=i,line=kind,centers=len(p)))
        lines.append(bank)
    mask=~held&~ambiguous;start=np.concatenate([pack(c)[:9] for c in cams])
    def pair(x):return [unpack(np.r_[x[:9],0,0]),unpack(np.r_[x[9:],0,0])]
    def residual(x,weight):
        cs=pair(x);pix=[((project(c,W[mask])-S[i][mask])/T[mask,None]).ravel() for i,c in enumerate(cs)]
        xyz=batch_triangulation(cs,[s[mask] for s in S])
        ls=[]
        for c,bank in zip(cs,lines):
            for name,p in bank.items():
                if len(p):ls.append(signed_line_error(c,p,name)*weight/np.sqrt(len(p)))
        prior=np.r_[(cs[0]['C'][2]-6)/.75,(cs[1]['C'][2]-7.5)/.75,(x[7]-750)/40,(x[8]-405)/40,(x[16]-750)/40,(x[17]-500)/40]
        return np.r_[*pix,((xyz-W[mask])/.4).ravel(),prior,*ls]
    def metrics(cs):
        r=evaluate(cs)
        r['lineRms']=[{n:float(np.sqrt(np.mean(signed_line_error(c,p,n)**2))) for n,p in bank.items() if len(p)} for c,bank in zip(cs,lines)]
        # Separate the two service-center points from holdout geometry;
        # these share the same lines as the new training evidence.
        other=[p for p in r['stereo'] if 'serve_center' not in p['name']]
        r['otherHoldoutRms']=float(np.sqrt(np.mean([p['error']**2 for p in other])))
        return r
    results={'base':metrics(cams)}
    out.mkdir(parents=True,exist_ok=True)
    for weight in (.5,1,2):
        r=least_squares(lambda x:residual(x,weight),start,loss='soft_l1',f_scale=1.5,max_nfev=500)
        cs=pair(r.x);k='line_'+str(weight);results[k]=metrics(cs)
        (out/(k+'.json')).write_text(json.dumps([{k:v.tolist() for k,v in c.items()} for c in cs],indent=2))
    (out/'report.json').write_text(json.dumps(dict(counts=counts,results=results,certified=False,limitations=['Hand-selected strips; quarter pixel sampling is not certified subpixel accuracy.','Service center holdouts share training lines.','Other holdouts still use original manual geometry.']),indent=2))
    print('CENTERS',counts)
    for k,r in results.items():print(k,'line rms',r['lineRms'],'3D',r['stereoError']['rms'],'vertical',r['verticalError']['rms'],'other',r['otherHoldoutRms'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('base','images','out'):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.base,a.images,a.out)
