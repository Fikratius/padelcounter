import json,re,html,sys,subprocess,requests,concurrent.futures
from pathlib import Path
out=Path('/kaggle/working'); subprocess.run([sys.executable,'-m','pip','install','-q','yt-dlp'],check=True,timeout=180)
ids=['-227334855_456239151', '-227334855_456241847', '-227334855_456242150', '-227334855_456242152', '-227334855_456242154', '-227334855_456242164', '-227334855_456242190', '-227334855_456242205', '-227334855_456242208', '-227334855_456242219', '-227334855_456242232', '-227334855_456242234', '-227334855_456242455', '-227334855_456242681', '-227334855_456242699', '-227334855_456242701', '-227334855_456242983', '-227334855_456242986', '-227334855_456242987', '-227334855_456243035', '-227334855_456243111', '-227334855_456243691', '-227334855_456243810', '-227334855_456244000', '-227334855_456244001', '-227334855_456244030', '-227334855_456244040', '-227334855_456244042', '-227334855_456244046', '-227334855_456244048', '-227334855_456244058', '-227334855_456244063', '-227334855_456244064', '-227334855_456244067', '-227334855_456244068', '-227334855_456244069', '-227334855_456244078', '-227334855_456244079', '-227334855_456244080', '-227334855_456244081', '-227334855_456244082', '-227334855_456244083', '-227334855_456244084', '-227334855_456244085', '-227334855_456244086', '-227334855_456244087', '-227334855_456244088', '-227334855_456244090']
def inspect(i):
 try:
  p=subprocess.run([sys.executable,'-m','yt_dlp','--skip-download','--no-playlist','--dump-single-json','--socket-timeout','15','--retries','1','https://vkvideo.ru/video'+i],capture_output=True,text=True,timeout=60,check=True); d=json.loads(p.stdout); return dict(id=i,title=d.get('title'),duration=d.get('duration'),url='https://vkvideo.ru/video'+i,status='candidate' if (d.get('duration') or 0)>=1200 else 'short_or_unknown')
 except Exception: return dict(id=i,status='metadata_failed')
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool: rows=list(pool.map(inspect,ids))
selected=[r for r in rows if r['status']=='candidate' and r['id']!='-227334855_456242150'][:9]
import hashlib
for r in selected:
 f=out/(r['id']+'.mp4')
 try:
  subprocess.run([sys.executable,'-m','yt_dlp','-f','url1080','--no-playlist','--max-filesize','1G','--socket-timeout','30','--retries','1','-o',str(f),r['url']],check=True,timeout=1200)
  m=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_format','-of','json',str(f)]));assert float(m['format']['duration'])>=1200
  with f.open('rb') as stream:r['sha256']=hashlib.file_digest(stream,'sha256').hexdigest()
  r.update(status='downloaded_candidate',bytes=f.stat().st_size)
 except Exception as e:r['status']='download_failed';r['error']=type(e).__name__
 (out/'inventory.json').write_text(json.dumps(dict(discovered=len(ids),selected=selected,all=rows,verified_full_matches=0),ensure_ascii=False,indent=2))
(out/'inventory.json').write_text(json.dumps(dict(discovered=len(ids),selected=selected,all=rows,verified_full_matches=0),ensure_ascii=False,indent=2)); print('candidates',len(selected),flush=True)
