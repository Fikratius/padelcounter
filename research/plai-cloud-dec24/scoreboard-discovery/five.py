import modal
app=modal.App('swoosh-plai-template-five');vol=modal.Volume.from_name('swoosh-results')
@app.function(image=modal.Image.debian_slim().apt_install('tesseract-ocr','ffmpeg').pip_install('opencv-python-headless','pytesseract','pillow','yt-dlp'),volumes={'/results':vol},timeout=1800)
def run():
 import cv2,pytesseract,json,subprocess
 from pathlib import Path
 from PIL import Image,ImageDraw
 p=Path('/results/scoreboard-template-five');p.mkdir(exist_ok=True)
 videos=list(Path('/results').rglob('*.mp4'));video=next((v for v in videos if '456242152' in str(v) or '0b538471853d0deb6719af6bcadceb0dab3d3cfb4ff6c26aeb32114b69e6c401' in str(v)),None)
 if video is None:
  video=Path('/tmp/source.mp4');subprocess.run(['yt-dlp','--no-playlist','-f','best[protocol^=http][ext=mp4]/best','-o',str(video),'https://vkvideo.ru/video-227334855_456242152'],check=True,timeout=600)
 cap=cv2.VideoCapture(str(video));rows=[]
 cells={'games_top':(385,49,32,28),'games_bottom':(385,89,32,28),'points_top':(435,49,42,28),'points_bottom':(435,89,42,28)}
 def glyph(f,rect):
  x,y,w,h=rect; g=cv2.cvtColor(f[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY); b=(g>185).astype('uint8'); pts=cv2.findNonZero(b)
  if pts is None:return None
  x,y,w,h=cv2.boundingRect(pts)
  if h<10 or w<5:return None
  return cv2.resize(b[y:y+h,x:x+w],(32,32),interpolation=cv2.INTER_NEAREST)
 import numpy as np
 templates={}
 for t,field,label in [(420,'points_top','30'),(600,'games_top','1'),(600,'games_bottom','0'),(368,'points_top','15'),(432,'points_top','40')]:
  cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,f=cap.read()
  if ok:templates[label]=glyph(f,cells[field])
 assert all(v is not None for v in templates.values())
 for t in range(0,2440,1):
  cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,f=cap.read()
  if not ok:continue
  fields={}
  for name,(x,y,w,h) in cells.items():
   q=glyph(f,(x,y,w,h));readings=[]
   if q is not None:
    scores=sorted((float(np.mean(q==v)),k) for k,v in templates.items() if not name.startswith('games') or k in ('0','1'));score,label=scores[-1]
    if score>=.90 and (len(scores)==1 or score-scores[-2][0]>=.08):readings=[dict(text=label,confidence=score*100)]
   fields[name]=readings
  rows.append(dict(t=t,fields=fields))
 cap.release();(p/'cells.json').write_text(json.dumps(dict(layout=cells,rows=rows,referenceVerified=False,independentOfReferee=True),indent=2));vol.commit();return dict(samples=len(rows),path=str(p))
@app.local_entrypoint()
def main():print(run.remote())
