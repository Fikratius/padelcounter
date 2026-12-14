"""Experimental no-checkpoint person proposals and appearance descriptors.
HOG is an availability baseline, not a validated sports player detector.
"""
import cv2 as cv
import numpy as np

class PlayerProposals:
    def __init__(self,cal):
        self.cal={k:np.asarray(v) for k,v in cal.items()}
        self.hog=cv.HOGDescriptor()
        self.hog.setSVMDetector(cv.HOGDescriptor_getDefaultPeopleDetector())

    def position(self,u,v):
        c=self.cal
        xy=cv.undistortPoints(np.asarray([[[u,v]]],float),c['K'],c['D'])[0,0]
        ray=np.r_[xy,1.]@c['R']
        if ray[2]>=-1e-8:return None
        p=c['C']-ray*c['C'][2]/ray[2]
        if .02<p[0]<9.98 and .02<p[1]<19.98 and abs(p[1]-10)>.15:return p[:2].tolist()
        return None

    def detect(self,img):
        boxes=[];scores=[]
        H,W=img.shape[:2]
        for x0,y0,x1,y1,scale in [(0,int(.40*H),W,H,1.),(int(.20*W),int(.12*H),int(.80*W),int(.58*H),2.5)]:
            crop=img[y0:y1,x0:x1]
            if scale!=1:crop=cv.resize(crop,None,fx=scale,fy=scale,interpolation=cv.INTER_LINEAR)
            bs,ws=self.hog.detectMultiScale(crop,winStride=(8,8),padding=(4,4),scale=1.08)
            for (x,y,w,h),conf in zip(bs,ws):
                u=x0+x/scale;v=y0+y/scale;w=w/scale;h=h/scale
                if conf<.45 or self.position(u+w/2,v+h-2) is None:continue
                boxes.append([float(u),float(v),float(w),float(h)]);scores.append(float(conf))
        if not boxes:return []
        keep=cv.dnn.NMSBoxes(boxes,scores,.45,.35)
        out=[]
        for j in np.asarray(keep).reshape(-1):
            x,y,w,h=boxes[j];p=self.position(x+w/2,y+h-2)
            crop=img[max(0,int(y+h*.18)):min(H,int(y+h*.52)),max(0,int(x+w*.24)):min(W,int(x+w*.76))]
            if p is None or crop.size<30:continue
            hsv=cv.cvtColor(crop,cv.COLOR_BGR2HSV)
            hist=cv.calcHist([hsv],[0,1,2],None,[8,3,3],[0,180,0,256,0,256]).ravel()
            if hist.sum()<=0:continue
            hist=np.sqrt(hist/hist.sum())
            out.append(dict(side=-1 if p[1]<10 else 1,xy=p,appearance=hist.tolist(),box=boxes[j],score=scores[j],source='hog_unvalidated'))
        return out


class YoloPlayerProposals(PlayerProposals):
    """Optional pixel detector; same court and appearance schema as HOG."""
    def __init__(self, cal, weights, device='cpu', imgsz=960, confidence=.25):
        from ultralytics import YOLO
        self.cal={k:np.asarray(v) for k,v in cal.items()}
        self.model=YOLO(str(weights)); self.device=device
        self.imgsz=imgsz; self.confidence=confidence

    def detect(self,img):
        H,W=img.shape[:2]; out=[]
        result=self.model.predict(img,device=self.device,classes=[0],imgsz=self.imgsz,conf=self.confidence,verbose=False)[0]
        for (x,y,x2,y2),score in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist()):
            w=x2-x; h=y2-y; p=self.position(x+w/2,y2-2)
            if p is None:continue
            crop=img[max(0,int(y+h*.18)):min(H,int(y+h*.52)),max(0,int(x+w*.24)):min(W,int(x+w*.76))]
            if crop.size<30:continue
            hsv=cv.cvtColor(crop,cv.COLOR_BGR2HSV)
            hist=cv.calcHist([hsv],[0,1,2],None,[8,3,3],[0,180,0,256,0,256]).ravel()
            if hist.sum()<=0:continue
            out.append(dict(side=-1 if p[1]<10 else 1,xy=p,appearance=np.sqrt(hist/hist.sum()).tolist(),box=[x,y,w,h],score=score,source='yolo_unvalidated'))
        return out
