import json,re,html,sys,subprocess,requests,concurrent.futures
from pathlib import Path
out=Path('/kaggle/working'); subprocess.run([sys.executable,'-m','pip','install','-q','yt-dlp'],check=True,timeout=180)
ids=set()
for url in ['https://vkvideo.ru/@plai.sport','https://vk.com/video/@plai.sport','https://vk.com/plai.sport']:
 try:
  r=requests.get(url,headers={'User-Agent':'Mozilla/5.0'},timeout=30); ids.update(re.findall(r'(?:video|video_id["\s:=]+)(-227334855_\d+)',html.unescape(r.text)))
 except Exception: pass
ids.add('-227334855_456242150')
def inspect(i):
 try:
  p=subprocess.run([sys.executable,'-m','yt_dlp','--skip-download','--no-playlist','--dump-single-json','--socket-timeout','15','--retries','1','https://vkvideo.ru/video'+i],capture_output=True,text=True,timeout=60,check=True); d=json.loads(p.stdout); return dict(id=i,title=d.get('title'),duration=d.get('duration'),url='https://vkvideo.ru/video'+i,status='candidate' if (d.get('duration') or 0)>=1200 else 'short_or_unknown')
 except Exception: return dict(id=i,status='metadata_failed')
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool: rows=list(pool.map(inspect,sorted(ids)[:60]))
selected=[r for r in rows if r['status']=='candidate'][:10]
(out/'inventory.json').write_text(json.dumps(dict(discovered=len(ids),selected=selected,all=rows,verified_full_matches=0),ensure_ascii=False,indent=2)); print('candidates',len(selected),flush=True)
