import base64,io,tarfile,subprocess,sys,os,json,hashlib
from pathlib import Path
root=Path('/kaggle/input'); out=Path('/kaggle/working'); repo=Path('/tmp/swoosh-twin-code'); repo.mkdir()
import shutil
code=next(root.rglob("plai_twin_pipeline.py")).parents[1]
shutil.copytree(code,repo,dirs_exist_ok=True)
(repo/'benchmark/__init__.py').touch()
subprocess.run([sys.executable,'-m','pip','install','av==16.1.0'],check=True,timeout=300)
pose=next(root.rglob('pose.json')); weights=next(root.rglob('ball.pt')); calibration=next(root.rglob('calibration.json'))
assert hashlib.sha256(weights.read_bytes()).hexdigest()=='f5e5b970854b8c5780e685825ba17c31e234bf4cef81c0b110ad8d0f9db73516'
results=[]
for ident in ['456242208','456242219','456242232','456242234','456242455','456242681']:
 try:
  video=next(root.rglob(f'*{ident}*.mp4')); dest=out/ident
  subprocess.run([sys.executable,'-m','swoosh500.plai_twin_pipeline',str(video),str(pose),str(repo/'benchmark/source_vision/plai_geometry_experimental.json'),str(weights),str(calibration),str(dest),'--end','60','--near-team','0','--mount','1','--export-pseudo','--match-id','plai-'+ident],cwd=repo,check=True,timeout=1800)
  results.append(json.loads((dest/'pseudo/manifest.json').read_text()))
 except Exception as e:results.append(dict(id=ident,error=str(e)))
 (out/'batch.json').write_text(json.dumps(results,indent=2))
