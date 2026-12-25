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
video=next(root.rglob('*456242455*.mp4'))
shadow=next(p for p in root.rglob('shadow-ball.pt') if hashlib.sha256(p.read_bytes()).hexdigest()=='9c5de4e2c112e02b363f4cd9c053ec946447607b860e4bd9e95699ad51e79102')
for name,w in [('v2',shadow)]:
 dest=out/name
 subprocess.run([sys.executable,'-m','swoosh500.plai_twin_pipeline',str(video),str(pose),str(repo/'benchmark/source_vision/plai_geometry_experimental.json'),str(w),str(calibration),str(dest),'--end','120','--near-team','0','--mount','1'],cwd=repo,check=True,timeout=3600)
 print(name,[str(x.relative_to(dest)) for x in dest.rglob('*.json')])
