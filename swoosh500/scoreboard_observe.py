"""Independent scoreboard OCR observations. Never import into referee inference."""
import argparse,json,hashlib
from pathlib import Path

def main():
    import cv2,pytesseract
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--roi',nargs=4,type=float,default=[0,0,.301,.235]);p.add_argument('--interval',type=float,default=1.)
    a=p.parse_args();x,y,w,h=a.roi
    if min(x,y)<0 or min(w,h,a.interval)<=0 or x+w>1 or y+h>1: p.error('invalid ROI or interval')
    cap=cv2.VideoCapture(str(a.video));fps=cap.get(cv2.CAP_PROP_FPS)
    if fps<=0:raise ValueError('video unavailable')
    step=max(1,round(fps*a.interval));n=0;rows=[]
    while True:
        ok=cap.grab()
        if not ok:break
        if n%step==0:
            ok,frame=cap.retrieve()
            if ok:
                H,W=frame.shape[:2];crop=frame[round(y*H):round((y+h)*H),round(x*W):round((x+w)*W)]
                gray=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),None,fx=3,fy=3)
                data=pytesseract.image_to_data(gray,config='--psm 6',output_type=pytesseract.Output.DICT)
                tokens=[dict(text=t,confidence=float(c),box=[data[k][i] for k in ('left','top','width','height')]) for i,(t,c) in enumerate(zip(data['text'],data['conf'])) if t.strip()]
                rows.append(dict(t=n/fps,tokens=tokens))
        n+=1
    cap.release();a.out.write_text(json.dumps(dict(schema='scoreboard-ocr-observations-v1',roi=a.roi,interval=a.interval,observations=rows,independentOfReferee=True,referenceVerified=False),ensure_ascii=False))
if __name__=='__main__':main()
