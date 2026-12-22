"""Independent PLAI cell OCR, calibrated in 3x ROI coordinates, not referee input."""
import argparse,json,hashlib
from pathlib import Path
CELLS={'games_top':(1160,145,90,90),'games_bottom':(1160,265,90,90),'points_top':(1300,145,135,90),'points_bottom':(1300,265,135,90)}
def main():
 import cv2,pytesseract
 p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('out',type=Path);p.add_argument('--end',type=float,default=300);a=p.parse_args()
 cap=cv2.VideoCapture(str(a.video));fps=cap.get(cv2.CAP_PROP_FPS);assert fps>0
 rows=[];n=0;step=round(fps)
 while n/fps<a.end and cap.grab():
  if n%step==0:
   ok,frame=cap.retrieve()
   if ok:
    if frame.shape[:2]!=(1080,1920):raise ValueError('layout requires 1920x1080')
    gray=cv2.resize(cv2.cvtColor(frame[:254,:578],cv2.COLOR_BGR2GRAY),None,fx=3,fy=3)
    fields={}
    for key,(x,y,w,h) in CELLS.items():
     crop=gray[y:y+h,x:x+w];crop=cv2.copyMakeBorder(crop,12,12,12,12,cv2.BORDER_REPLICATE)
     d=pytesseract.image_to_data(crop,config='--psm 7 -c tessedit_char_whitelist=0123456789AD',output_type=pytesseract.Output.DICT)
     tokens=[{'text':v,'confidence':float(c)} for v,c in zip(d['text'],d['conf']) if v.strip()];fields[key]=tokens
    rows.append({'t':n/fps,'fields':fields})
  n+=1
 cap.release();a.out.write_text(json.dumps({'schema':'plai-cell-ocr-v1','layout':CELLS,'rows':rows,'referenceVerified':False,'independentOfReferee':True}));print('samples',len(rows))
if __name__=='__main__':main()
