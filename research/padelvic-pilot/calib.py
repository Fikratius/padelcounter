import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import cv2 as cv,numpy as np,openpyxl,json
from scipy.optimize import least_squares
def build(i):
 # Coordinates x=lateral from left, y=longitudinal from near glass, z=up.
 world=np.array([[0,20,4],[10,20,4],[0,0,4],[10,0,4],[0,0,3],[10,0,3],[5,10,.88],[5,10,0],[5,3.05,0],[5,16.95,0],[0,3.05,0],[10,3.05,0],[0,16.95,0],[10,16.95,0]],float)
 cams={1:[[517,108],[980,106],[20,284],[1484,277],[48,419],[1455,416],[751,361],[751,416],[749,614],[751,314],[235,612],[1263,615],[472,313],[1026,314]],2:[[493,144],[979,141],[15,504],[1490,494],[46,638],[1457,634],[735,453],[736,511],[743,770],[735,374],[195,768],[1296,770],[463,372],[1009,375]]}
 screen=np.array(cams[i],float); height=810 if i==1 else 1000
 def o(p):return (p[:3],p[3:6],np.array([[p[6],0,p[7]],[0,p[6],p[8]],[0,0,1.]]),np.array([p[9],p[10],0,0,0]))
 def project(p,W):return cv.projectPoints(W,*o(p))[0][:,0,:]
 p0=[2.6,0,0,-5,2,14,1400,750,height/2,0,0]
 fit=least_squares(lambda p:np.r_[((project(p,world)-screen)).ravel(),(p[7]-750)/25,(p[8]-height/2)/25,p[9]*4.,p[10]*10.],p0,loss='soft_l1',f_scale=3,max_nfev=1000)
 p=fit.x; print(i,'residuals',np.round(project(p,world)-screen,1).tolist(),'parameters',np.round(p,3).tolist())
 # P=(R,t) after undistortion into normalized camera plane
 r,t,K,D=o(p);R=cv.Rodrigues(r)[0];C=-R.T@t; print('center',C)
 return dict(r=r.tolist(),t=t.tolist(),R=R.tolist(),K=K.tolist(),D=D.tolist(),C=C.tolist())
if __name__=='__main__':json.dump([build(i) for i in [1,2]],open('calibration.json','w'))
